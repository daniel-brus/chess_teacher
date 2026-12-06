from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from chess_teacher.maintenance import log_paths
from chess_teacher.maintenance.dataclasses import (
    ExceptionHourlyCount,
    LogLevelHourlyCount,
    RawLog,
    WarningErrorLog,
)
from chess_teacher.maintenance.transformations import (
    NO_EXC_TYPE_LABEL,
    WARNING_ERROR_LEVELS,
    FilterWarningErrorLevelsTransformation,
    ParseLogTimestampColumnsTransformation,
)
from chess_teacher.utils.cache_utils import invalidate_admin_log_aggregates_cache
from chess_teacher.utils.db.client import DatabaseClient, MergeStrategy, _rows_to_polars_dataframe
from chess_teacher.utils.files.file_utils import FileType
from chess_teacher.utils.general_utils import get_current_datetime, quote_ident, quote_literal
from chess_teacher.utils.metadata_utils import TableMetadata
from chess_teacher.utils.object_storage.base import ObjectStorage
from chess_teacher.utils.object_storage.factory import get_raw_storage
from chess_teacher.utils.pipeline_utils.pipeline_base import (
    PipelineContext,
    PipelineRunResult,
    PipelineStep,
)
from chess_teacher.utils.pipeline_utils.pipeline_steps import (
    LoadingStrategy,
    StorageToTableStep,
    TransformStep,
)
from chess_teacher.utils.pipeline_utils.transformations import (
    CastToDatetimeTransformation,
    RenameColumnsTransformation,
)

_RAW_LOG_RETENTION = timedelta(days=30)
_WARNING_ERROR_LOG_RETENTION = timedelta(days=365)
_S3_LOG_RETENTION = timedelta(days=30)
_LOG_AGGREGATION_WINDOW = timedelta(days=7)
_ALREADY_LOADED_CHUNK_SIZE = 500


class LogSegmentLoadError(ValueError):
    """One or more log segments failed. Non-retryable so a partial ingest is not replayed."""


def _hour_bucket_sql(column: str = "ts") -> str:
    ident = quote_ident(column)
    return f"(date_trunc('hour', {ident} AT TIME ZONE 'UTC') AT TIME ZONE 'UTC')"


def _warning_error_level_sql(column_prefix: str) -> str:
    column = f"{column_prefix}{quote_ident('level')}"
    levels = ", ".join(quote_literal(level) for level in sorted(WARNING_ERROR_LEVELS))
    return f"{column} IN ({levels})"


def _load_grouped_frame(
    step: AggregateLogLevelHourlyStep | AggregateExceptionHourlyStep,
    db_client: DatabaseClient,
    context: PipelineContext,
    *,
    window_label: str,
) -> pl.DataFrame:
    source = step.source_table_metadata.qualified_name_sql()
    if not db_client.table_exists(step.source_table_metadata):
        step.logger.warning(
            f"[{step.name}] Source table {source} does not exist; using empty frame."
        )
        return pl.DataFrame()
    window_start = get_current_datetime() - _LOG_AGGREGATION_WINDOW
    context.progress_update(f"Reading {window_label} since {window_start.isoformat()}...")
    sql = step.aggregation_sql(window_start.isoformat())
    rows = db_client.engine.execute_parameterized_query(sql, {})
    return _rows_to_polars_dataframe(rows, step.table_metadata)


class DeleteOldRecordsStep(PipelineStep):
    def __init__(
        self,
        name: str,
        metadata: TableMetadata,
        column: str,
        *,
        retention_period: timedelta,
        additional_where: str | None = None,
    ):
        super().__init__(name, critical=False)
        self.metadata = metadata
        self.column = column
        self.retention_period = retention_period
        self.additional_where = additional_where

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        """Delete old records from the table"""
        db_client.ensure_metadata(self.metadata)
        cutoff_datetime = get_current_datetime() - self.retention_period
        where = f"""{self.column} < '{cutoff_datetime.isoformat()}'""" + (
            f" AND ({self.additional_where})" if self.additional_where else ""
        )
        rows_deleted = db_client.delete_where(self.metadata, where=where)
        context.progress_update(
            f"Deleted {rows_deleted} old record{'s' if rows_deleted != 1 else ''}."
        )
        self.logger.info(
            f"Deleted {rows_deleted} old records from {self.metadata.qualified_name_sql()} ({where})"
        )
        return


class LoadRawLogsStep(StorageToTableStep):
    """Load shipped JSON-lines log segments from object storage into logs.raw_logs.

    Segments under ``closed/`` are pending ingest. Each new key is downloaded,
    transformed, and inserted on its own, then moved to ``processed/`` before the
    next file is opened. Retention cleanup lives in :class:`DeleteOldS3LogFilesStep`.
    """

    CLOSED_LOG_STORAGE_PREFIX = log_paths.CLOSED_LOG_STORAGE_PREFIX
    PROCESSED_LOG_STORAGE_PREFIX = log_paths.PROCESSED_LOG_STORAGE_PREFIX
    QUARANTINE_LOG_STORAGE_PREFIX = "logs/python/quarantine"
    LOG_FILE_SUFFIX = "log"

    def __init__(self, *, storage: ObjectStorage | None = None) -> None:
        super().__init__(
            name="load_raw_logs",
            storage_path=self.CLOSED_LOG_STORAGE_PREFIX,
            file_type=FileType.JSONL,
            data_class=RawLog,
            storage=storage,
            transformations=[
                RenameColumnsTransformation({
                    "_source_file": "source_file",
                    "_ingestion_ts": "loaded_at",
                }),
                ParseLogTimestampColumnsTransformation(),
                CastToDatetimeTransformation(columns=["loaded_at"]),
            ],
            quarantine_path=self.QUARANTINE_LOG_STORAGE_PREFIX,
            loading_strategy=LoadingStrategy.INSERT_IGNORE,
        )

    @staticmethod
    def relative_closed_log_key(source_file: str) -> str:
        """Return the path under ``CLOSED_LOG_STORAGE_PREFIX`` for a storage key."""
        return log_paths.relative_closed_log_key(source_file)

    @classmethod
    def processed_key_for_closed(cls, closed_key: str) -> str:
        """Map a ``closed/`` key to the matching ``processed/`` key."""
        relative = ObjectStorage.relative_key_under(closed_key, cls.CLOSED_LOG_STORAGE_PREFIX)
        return ObjectStorage.resolve_key(cls.PROCESSED_LOG_STORAGE_PREFIX, relative)

    @staticmethod
    def parse_closed_log_hostname(source_file: str) -> str:
        """
        Parse hostname/pod from a closed log segment storage key.

        Expected layout: ``.../closed/{YYYY}/{MM}/{DD}/{hostname}/{segment}.log``
        """
        return log_paths.parse_closed_log_hostname(source_file)

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        """Insert each new segment, then move that key to ``processed/``.

        A bad segment is quarantined and the loop continues. When any segment
        failed, raise after the loop so the step result is a failure and the
        successful files stay stored.
        """
        self._resolve_storage_paths(db_client, context)
        self._loaded_keys = []
        db_client.ensure_metadata(self.table_metadata)
        storage = self._get_storage()
        keys = storage.list_keys(
            self.storage_path,
            recursive=self.recursive,
            suffix=self.LOG_FILE_SUFFIX,
            glob_pattern=self.glob_pattern,
        )
        if not keys:
            self.logger.warning(
                f"[{self.name}] No objects found at {self.storage_path} "
                f"(recursive={self.recursive}, suffix=.{self.LOG_FILE_SUFFIX})."
            )
            context.progress_pop()
            context.progress_warning("No log files found to load.")
            return

        already_loaded = self._already_loaded_source_files(db_client, keys)
        stale_keys = [key for key in keys if key in already_loaded]
        if stale_keys:
            self._move_keys_to_processed(stale_keys, context)
            keys = [key for key in keys if key not in already_loaded]
        if not keys:
            context.progress_pop()
            context.progress_success("No new log files to load.")
            return

        file_total = len(keys)
        context.progress_update(
            f"Found {file_total} new log file{'s' if file_total != 1 else ''} to load."
        )
        failures: list[str] = []
        for file_index, key in enumerate(keys, start=1):
            context.progress_update(f"Loading log file {file_index}/{file_total}...")
            self.logger.info(f"[{self.name}] Loading {key}.")
            try:
                frame = self._frame_for_key(storage, key)
                self._process_loaded_frame(db_client, context, frame)
            except Exception as exc:
                self.logger.warning(f"[{self.name}] Failed to load {key}: {exc}")
                self._quarantine_keys([key])
                failures.append(f"{key}: {exc}")
                continue
            self._loaded_keys.append(key)
            context.loaded_storage_keys.append(key)
            self._move_keys_to_processed([key], context)

        loaded = len(self._loaded_keys)
        self.logger.info(
            f"[{self.name}] Inserted {loaded}/{file_total} log file"
            f"{'s' if file_total != 1 else ''}."
        )
        if failures:
            raise LogSegmentLoadError(
                f"Failed to load {len(failures)} log segment(s): " + "; ".join(failures)
            )

    def _already_loaded_source_files(self, db_client: DatabaseClient, keys: list[str]) -> set[str]:
        """Return which of ``keys`` are already present in ``logs.raw_logs``."""
        if not keys:
            return set()
        meta = RawLog.get_metadata()
        if not db_client.table_exists(meta):
            return set()
        found: set[str] = set()
        table = meta.qualified_name_sql()
        chunk_size = _ALREADY_LOADED_CHUNK_SIZE
        for offset in range(0, len(keys), chunk_size):
            chunk = keys[offset : offset + chunk_size]
            placeholders = ", ".join(f":source_file_{index}" for index in range(len(chunk)))
            sql = f"SELECT source_file FROM {table} WHERE source_file IN ({placeholders})"
            params = {f"source_file_{index}": key for index, key in enumerate(chunk)}
            rows = db_client.engine.execute_parameterized_query(sql, params)
            found.update(row["source_file"] for row in rows if row.get("source_file"))
        return found

    def _move_keys_to_processed(self, keys: list[str], context: PipelineContext) -> None:
        if not keys:
            return
        storage = self._get_storage()
        moved = 0
        for key in keys:
            destination = self.processed_key_for_closed(key)
            try:
                # overwrite=True skips HeadObject (Class B) on the destination.
                storage.move(key, destination, overwrite=True)
                moved += 1
                self.logger.info(f"[{self.name}] Moved {key} -> {destination}.")
            except Exception as e:
                self.logger.error(f"[{self.name}] Failed to move {key} to processed: {e}")
        if moved:
            context.progress_update(
                f"Moved {moved} ingested log segment{'s' if moved != 1 else ''} "
                f"to {self.PROCESSED_LOG_STORAGE_PREFIX}."
            )
            self.logger.info(
                f"[{self.name}] Moved {moved} ingested log segment(s) to "
                f"{self.PROCESSED_LOG_STORAGE_PREFIX}."
            )

    def _frame_for_key(self, storage: ObjectStorage, key: str) -> pl.DataFrame:
        """Download one segment. Records are not kept after this frame is saved."""
        file_records = self.file_loader.load_key(storage, key)
        self.logger.info(f"[{self.name}] Loaded {len(file_records)} records from {key}.")
        if not file_records:
            return pl.DataFrame()
        ingestion_ts = get_current_datetime()
        for record in file_records:
            record["_source_file"] = key
            record["_ingestion_ts"] = ingestion_ts
        return pl.DataFrame(file_records)

    def _load_records(self, db_client: DatabaseClient, context: PipelineContext) -> pl.DataFrame:
        del db_client, context
        raise LogSegmentLoadError("LoadRawLogsStep inserts one segment at a time; call run().")


class PromoteWarningErrorLogsStep(TransformStep):
    """Copy WARNING, ERROR, and CRITICAL rows from raw_logs into warning_error_logs."""

    def __init__(self) -> None:
        super().__init__(
            name="promote_warning_error_logs",
            source_data_class=RawLog,
            target_data_class=WarningErrorLog,
            on="log_id",
            transformations=[FilterWarningErrorLevelsTransformation()],
            loading_strategy=LoadingStrategy.INSERT_IGNORE,
        )

    def _extra_source_where(self, column_prefix: str) -> str | None:
        return _warning_error_level_sql(column_prefix)


class AggregateLogLevelHourlyStep(TransformStep):
    """Aggregate raw_logs from the last 7 days into hourly level counts."""

    def __init__(self) -> None:
        super().__init__(
            name="aggregate_log_level_hourly_counts",
            source_data_class=RawLog,
            target_data_class=LogLevelHourlyCount,
            on=None,
            transformations=[],
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=MergeStrategy.upsert(),
        )

    def aggregation_sql(self, window_start_iso: str) -> str:
        """Group the small columns in SQL. ``msg`` and ``traceback`` stay in the table."""
        source = self.source_table_metadata.qualified_name_sql()
        hostname = log_paths.log_source_hostname_sql(quote_ident("source_file"))
        bucket = _hour_bucket_sql()
        return (
            "SELECT "
            f"{bucket} AS {quote_ident('bucket_start')}, "
            f"{quote_ident('environment')}, "
            f"{quote_ident('level')}, "
            f"{quote_ident('logger')}, "
            f"{hostname} AS {quote_ident('hostname')}, "
            f"COUNT(*)::integer AS {quote_ident('log_count')} "
            f"FROM {source} "
            f"WHERE {quote_ident('ts')} >= {quote_literal(window_start_iso)} "
            "GROUP BY 1, 2, 3, 4, 5"
        )

    def _load_records(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        del after_key
        return _load_grouped_frame(
            self,
            db_client,
            context,
            window_label="raw logs",
        )


class AggregateExceptionHourlyStep(TransformStep):
    """Aggregate warning/error logs from the last 7 days into hourly counts by level and exc_type."""

    def __init__(self) -> None:
        super().__init__(
            name="aggregate_exception_hourly_counts",
            source_data_class=WarningErrorLog,
            target_data_class=ExceptionHourlyCount,
            on=None,
            transformations=[],
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=MergeStrategy.upsert(),
        )

    def aggregation_sql(self, window_start_iso: str) -> str:
        """Group warning/error rows in SQL. ``msg`` and ``traceback`` are not selected."""
        source = self.source_table_metadata.qualified_name_sql()
        bucket = _hour_bucket_sql()
        exc_type = f"COALESCE({quote_ident('exc_type')}, {quote_literal(NO_EXC_TYPE_LABEL)})"
        return (
            "SELECT "
            f"{bucket} AS {quote_ident('bucket_start')}, "
            f"{quote_ident('environment')}, "
            f"{quote_ident('level')}, "
            f"{exc_type} AS {quote_ident('exc_type')}, "
            f"COUNT(*)::integer AS {quote_ident('exception_count')} "
            f"FROM {source} "
            f"WHERE {quote_ident('ts')} >= {quote_literal(window_start_iso)} "
            f"AND {_warning_error_level_sql('')} "
            "GROUP BY 1, 2, 3, 4"
        )

    def _load_records(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        del after_key
        return _load_grouped_frame(
            self,
            db_client,
            context,
            window_label="warning/error logs",
        )


class DeleteOldRawLogsStep(DeleteOldRecordsStep):
    def __init__(self) -> None:
        super().__init__(
            "delete_old_raw_logs",
            RawLog.get_metadata(),
            "ts",
            retention_period=_RAW_LOG_RETENTION,
        )


class DeleteOldWarningErrorLogsStep(DeleteOldRecordsStep):
    def __init__(self) -> None:
        super().__init__(
            "delete_old_warning_error_logs",
            WarningErrorLog.get_metadata(),
            "ts",
            retention_period=_WARNING_ERROR_LOG_RETENTION,
        )


class DeleteOldS3LogFilesStep(PipelineStep):
    """Delete log segments older than the retention window (by path date).

    Cleans ``processed/`` (normal post-ingest archive) and ``closed/`` (orphans
    that never loaded).
    """

    PROCESSED_LOG_STORAGE_PREFIX = LoadRawLogsStep.PROCESSED_LOG_STORAGE_PREFIX
    CLOSED_LOG_STORAGE_PREFIX = LoadRawLogsStep.CLOSED_LOG_STORAGE_PREFIX
    LOG_FILE_SUFFIX = "log"

    def __init__(self, *, storage: ObjectStorage | None = None) -> None:
        super().__init__("delete_old_s3_log_files", critical=False)
        self._storage = storage

    @staticmethod
    def parse_log_path_date(relative_key: str) -> date | None:
        """
        Parse the log segment date from a key relative to a buffer folder prefix.

        Expected layout: ``{YYYY}/{MM}/{DD}/{hostname}/{segment}.log``
        """
        return log_paths.parse_closed_log_path_date(relative_key)

    @classmethod
    def parse_closed_log_path_date(cls, relative_key: str) -> date | None:
        """Alias for :meth:`parse_log_path_date` (kept for existing call sites)."""
        return cls.parse_log_path_date(relative_key)

    def _get_storage(self) -> ObjectStorage:
        return self._storage if self._storage is not None else get_raw_storage()

    def _keys_past_retention(
        self, storage: ObjectStorage, prefix: str, cutoff_date: date
    ) -> list[str]:
        keys = storage.list_keys(prefix, recursive=True, suffix=self.LOG_FILE_SUFFIX)
        to_delete: list[str] = []
        for key in keys:
            relative = ObjectStorage.relative_key_under(key, prefix)
            path_date = self.parse_log_path_date(relative)
            if path_date is None:
                self.logger.warning(f"[{self.name}] Skipping key with unparseable path date: {key}")
                continue
            if path_date < cutoff_date:
                to_delete.append(key)
        return to_delete

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        storage = self._get_storage()
        cutoff_date = (get_current_datetime() - _S3_LOG_RETENTION).date()
        to_delete = self._keys_past_retention(
            storage, self.PROCESSED_LOG_STORAGE_PREFIX, cutoff_date
        )
        to_delete.extend(
            self._keys_past_retention(storage, self.CLOSED_LOG_STORAGE_PREFIX, cutoff_date)
        )

        if not to_delete:
            context.progress_update("No old S3 log files to delete.")
            self.logger.info(f"[{self.name}] No S3 log files older than {cutoff_date}.")
            return

        storage.delete_keys(to_delete)
        context.progress_update(
            f"Deleted {len(to_delete)} old S3 log file{'s' if len(to_delete) != 1 else ''}."
        )
        self.logger.info(
            f"[{self.name}] Deleted {len(to_delete)} S3 log file(s) with path date before {cutoff_date}."
        )


class InvalidateAdminLogDashboardCacheStep(PipelineStep):
    """Drop Redis cache for admin log dashboard aggregate tables."""

    def __init__(self) -> None:
        super().__init__("invalidate_admin_log_dashboard_cache", critical=False)

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        invalidate_admin_log_aggregates_cache()
        context.progress_update("Admin log dashboard cache invalidated.")
        self.logger.info("[%s] Invalidated admin log dashboard Redis cache.", self.name)


class ClearOrphanedPipelineRunLocksStep(DeleteOldRecordsStep):
    """Clear orphaned pipeline run locks"""

    _RETENTION_PERIOD: timedelta = timedelta(days=1)

    def __init__(self):
        super().__init__(
            "clear_orphaned_pipeline_run_locks",
            PipelineRunResult.get_metadata(),
            "started_at",
            retention_period=self._RETENTION_PERIOD,
            additional_where="finished_at = '1970-01-01 00:00:00+00'",
        )
