from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum
from typing import ClassVar
from uuid import uuid4

import polars as pl

from chess_teacher.utils.db.client import (
    DatabaseClient,
    MergeStrategy,
    WriteResult,
    _rows_to_polars_dataframe,
)
from chess_teacher.utils.exception_utils import MetadataError, PipelineError
from chess_teacher.utils.files.file_loader import FileLoader, FileLoaderFactory
from chess_teacher.utils.files.file_utils import FileType, TextStreamSource
from chess_teacher.utils.general_utils import (
    generate_ident_is_literal,
    get_current_datetime,
    quote_ident,
    quote_literal,
)
from chess_teacher.utils.metadata_utils import TableMetadata
from chess_teacher.utils.object_storage.base import ObjectStorage
from chess_teacher.utils.object_storage.factory import get_raw_storage
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext, PipelineStep
from chess_teacher.utils.pipeline_utils.transformations import (
    AssertUniqueColumnsTransformation,
    CastDataTypeTransformation,
    CastToDatetimeTransformation,
    DataFrameTransformation,
    FilterColumnsTransformation,
    IncrementalFilterTransformation,
)
from chess_teacher.utils.process_utils import snapshot_host_pressure
from chess_teacher.utils.table_data_class import TableDataClass


class LoadingStrategy(StrEnum):
    APPEND = "append"
    INSERT_IGNORE = "insert_ignore"
    OVERWRITE = "overwrite"
    MERGE = "merge"


MetadataTransformationFactory = Callable[[type[TableDataClass]], DataFrameTransformation]


class LoadToDatabaseStep(PipelineStep):
    """Load data from arbitrary source into a table."""

    DEFAULT_TRANSFORMATIONS: ClassVar[list[MetadataTransformationFactory]] = [
        CastDataTypeTransformation,
        FilterColumnsTransformation,
    ]

    def __init__(
        self,
        name: str,
        data_class: type[TableDataClass],
        transformations: list[DataFrameTransformation] = [],
        *,
        loading_strategy: LoadingStrategy,
        merge_strategy: MergeStrategy | None = None,
        cascade: bool | None = None,
        match_condition: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.data_class = data_class
        self.table_metadata = data_class.get_metadata()

        # apply metadata-dependent transformations after the user-provided transformations
        default_transformations: list[DataFrameTransformation] = [
            transformation(data_class) for transformation in self.DEFAULT_TRANSFORMATIONS
        ]
        primary_key = self.table_metadata.primary_key
        if primary_key:
            default_transformations.append(
                AssertUniqueColumnsTransformation(
                    list(primary_key),
                    label=", ".join(primary_key),
                )
            )
        self.transformations = transformations + default_transformations

        self.loading_strategy = loading_strategy
        # load strategy-specific configurations
        if loading_strategy == LoadingStrategy.MERGE:
            self.merge_strategy = merge_strategy or MergeStrategy.upsert()
            self.match_condition = match_condition
        elif loading_strategy == LoadingStrategy.OVERWRITE:
            self.cascade = cascade

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        table = self.table_metadata.qualified_name_sql()
        self.logger.info(
            f"[{self.name}] Loading into {table} (strategy={self.loading_strategy.value})."
        )
        if self.loading_strategy == LoadingStrategy.MERGE:
            merge_label = self.merge_strategy
            self.logger.info(
                f"[{self.name}] Merge strategy: "
                f"matched={merge_label.when_matched}, "
                f"not_matched_by_target={merge_label.when_not_matched_by_target}, "
                f"not_matched_by_source={merge_label.when_not_matched_by_source}."
            )

        db_client.ensure_metadata(self.table_metadata)

        df = self._load_records(db_client, context)
        self._process_loaded_frame(db_client, context, df)

    def _process_loaded_frame(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        df: pl.DataFrame,
    ) -> None:
        """Transform ``df`` and save it (or no-op on empty)."""
        table = self.table_metadata.qualified_name_sql()
        self.logger.info(f"[{self.name}] Loaded {df.height} rows, {df.width} columns.")
        context.progress_update(f"Loaded {df.height} record{'s' if df.height != 1 else ''}.")

        if df.height == 0:
            context.progress_pop()
            if self.loading_strategy == LoadingStrategy.OVERWRITE:
                self.logger.warning(f"[{self.name}] Source returned no rows.")
                context.progress_warning(f"No records to load into table {table}. Continuing...")
                self.logger.warning(
                    f"[{self.name}] Overwrite will truncate {table} and leave it empty."
                )
            else:
                self.logger.info(
                    f"[{self.name}] Source returned no rows; nothing to load, skipping."
                )
                context.progress_update(f"No records to load into table {table}. Continuing...")
            return

        for transformation in self.transformations:
            transformation.bind_checkpoint(
                db_client=db_client,
                table_metadata=self.table_metadata,
            )

        transform_total = len(self.transformations)
        for index, transformation in enumerate(self.transformations, start=1):
            before_rows = df.height
            transform_name = type(transformation).__name__
            context.progress_update(
                f"Transformation {index}/{transform_total}: {transform_name}..."
            )
            transform_started = snapshot_host_pressure()
            transform_t0 = time.monotonic()
            df = transformation.transform(df)
            transform_ended = snapshot_host_pressure()
            self.logger.info(
                f"[{self.name}] Transformation {index}/{len(self.transformations)} "
                f"({transform_name}): {before_rows} -> {df.height} rows "
                f"duration_s={time.monotonic() - transform_t0:.2f} "
                f"delta_rss_mb={transform_ended.rss_mb - transform_started.rss_mb:.1f} "
                f"{transform_ended.format_fields()}"
            )
            if df.height == 0:
                self.logger.info(
                    f"[{self.name}] No rows remaining after {transform_name}; "
                    "skipping remaining transformations."
                )
                break

        if df.height == 0:
            self.logger.info(f"[{self.name}] No rows after transformations; skipping save.")
            context.progress_pop()
            context.progress_success(f"No records to save to {table}.")
            return

        context.progress_update(
            f"Saving {df.height} record{'s' if df.height != 1 else ''} to {table}..."
        )
        save_t0 = time.monotonic()
        result = self._save_records(db_client, self.table_metadata, df)
        self._after_save(context, df)
        self.logger.info(
            f"[{self.name}] Saved to {table}: "
            f"inserted={result.rows_inserted}, updated={result.rows_updated}, "
            f"deleted={result.rows_deleted} duration_s={time.monotonic() - save_t0:.2f}."
        )
        context.progress_pop()
        context.progress_success(
            f"Saved records to {table}: {result.rows_inserted} inserted, "
            f"{result.rows_updated} updated, {result.rows_deleted} deleted."
        )

    def _after_save(self, context: PipelineContext, df: pl.DataFrame) -> None:
        """Hook called with the transformed frame after it was saved."""
        del context, df

    def _save_records(
        self,
        db_client: DatabaseClient,
        table_metadata: TableMetadata,
        data: pl.DataFrame,
    ) -> WriteResult:
        """Save records to the given table using the configured loading strategy."""
        db_client.ensure_metadata(table_metadata)
        try:
            table_metadata.validate_dataframe_for_load(data, log=self.logger)
        except MetadataError as e:
            self.logger.log_and_raise(e)
        self.logger.info(
            f"[{self.name}] Schema reconciled for {table_metadata.qualified_name_sql()}."
        )
        try:
            match self.loading_strategy:
                case LoadingStrategy.APPEND:
                    return db_client.insert(data, table_metadata, on_conflict="error")
                case LoadingStrategy.INSERT_IGNORE:
                    return db_client.insert(data, table_metadata, on_conflict="nothing")
                case LoadingStrategy.OVERWRITE:
                    return db_client.overwrite(
                        data,
                        table_metadata,
                        cascade=self.cascade if self.cascade is not None else False,
                    )
                case LoadingStrategy.MERGE:
                    return db_client.merge(
                        data,
                        table_metadata,
                        strategy=self.merge_strategy,
                        match_condition=self.match_condition,
                    )
                case _:
                    raise ValueError(f"Unsupported loading strategy: {self.loading_strategy.value}")
        except Exception as e:
            self.logger.log_and_raise(e)
            raise

    def _load_records(self, db_client: DatabaseClient, context: PipelineContext) -> pl.DataFrame:
        """Load records from the source into a Polars DataFrame."""
        raise NotImplementedError


class TransformStep(LoadToDatabaseStep):
    """Load data from a table, transform it and save it to another table.

    When ``batch_size`` is set, source rows are processed in keyset pages
    (``ORDER BY`` + ``LIMIT``), saving after each page so a large backlog cannot
    OOM the whole step. Pages advance even when a batch transforms to zero rows
    (e.g. all PGNs filtered), so bad source rows cannot stall the loop.
    """

    def __init__(
        self,
        name: str,
        source_data_class: type[TableDataClass],
        target_data_class: type[TableDataClass],
        transformations: list[DataFrameTransformation] = [],
        *,
        on: str | None = None,
        source_column: str | None = None,
        loading_strategy: LoadingStrategy,
        merge_strategy: MergeStrategy | None = None,
        cascade: bool | None = None,
        match_condition: str | None = None,
        source_columns: list[str] | None = None,
        batch_size: int | None = None,
    ) -> None:
        resolved_merge = merge_strategy or MergeStrategy.upsert()
        if on is not None and resolved_merge.when_not_matched_by_source == "delete":
            raise ValueError(
                "TransformStep cannot combine an incremental filter (on=...) with "
                "full_sync merge strategy; use on=None for full_reload mode."
            )
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")

        self._incremental_filter = IncrementalFilterTransformation(
            target_data_class=target_data_class,
            on=on,
            source_column=source_column,
        )
        super().__init__(
            name=name,
            data_class=target_data_class,
            transformations=[self._incremental_filter, *transformations],
            loading_strategy=loading_strategy,
            merge_strategy=resolved_merge,
            cascade=cascade,
            match_condition=match_condition,
        )
        self.source_table_metadata = source_data_class.get_metadata()
        self.source_columns = source_columns
        self.on = on
        self.source_column = source_column if source_column is not None else on
        self.batch_size = batch_size

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        db_client.ensure_metadata(self.source_table_metadata)
        scope_where = self._optional_scope_where_clause(self.table_metadata, context)
        self._incremental_filter.db_client = db_client
        self._incremental_filter.set_scope_where(scope_where)
        if (
            self.loading_strategy == LoadingStrategy.MERGE
            and self.merge_strategy.when_not_matched_by_source == "delete"
        ):
            self.match_condition = scope_where

        if self.batch_size is None:
            super().run(db_client, context)
            return

        table = self.table_metadata.qualified_name_sql()
        self.logger.info(
            f"[{self.name}] Loading into {table} (strategy={self.loading_strategy.value}, "
            f"batch_size={self.batch_size})."
        )
        if self.loading_strategy == LoadingStrategy.MERGE:
            merge_label = self.merge_strategy
            self.logger.info(
                f"[{self.name}] Merge strategy: "
                f"matched={merge_label.when_matched}, "
                f"not_matched_by_target={merge_label.when_not_matched_by_target}, "
                f"not_matched_by_source={merge_label.when_not_matched_by_source}."
            )
        db_client.ensure_metadata(self.table_metadata)

        after_key: str | None = None
        batch_idx = 0
        any_loaded = False
        while True:
            batch_idx += 1
            df = self._load_records(db_client, context, after_key=after_key)
            if df.height == 0:
                if not any_loaded:
                    self._process_loaded_frame(db_client, context, df)
                else:
                    self.logger.info(
                        f"[{self.name}] Batched load finished after {batch_idx - 1} batch(es)."
                    )
                return

            any_loaded = True
            order_column = self._batch_order_column()
            if order_column not in df.columns:
                raise PipelineError(
                    f"[{self.name}] Batch order column {order_column!r} missing from "
                    f"loaded frame columns={df.columns}."
                )
            # Advance keyset from the source page before transforms drop rows.
            after_key = str(df.sort(order_column)[order_column][-1])
            self.logger.info(
                f"[{self.name}] Batch {batch_idx}: {df.height} source row(s) "
                f"(through {order_column}={after_key!r})."
            )
            self._process_loaded_frame(db_client, context, df)

    def _batch_order_column(self) -> str:
        """Stable keyset column for batched reads."""
        if self.source_column is not None:
            return self.source_column
        primary_key = self.source_table_metadata.primary_key
        if primary_key:
            return primary_key[0]
        raise PipelineError(
            f"[{self.name}] batch_size requires source_column or a source primary key "
            "for keyset pagination."
        )

    @staticmethod
    def _optional_scope_where_clause(
        table: TableMetadata,
        context: PipelineContext,
    ) -> str | None:
        """Return a scope WHERE clause when context and table columns allow it."""
        columns = table.column_names()
        if context.account_id is not None and "account_id" in columns:
            return generate_ident_is_literal("account_id", context.account_id)
        if context.user_id is not None and "user_id" in columns:
            return generate_ident_is_literal("user_id", context.user_id)
        return None

    @staticmethod
    def _context_where_clause(
        source_table: TableMetadata,
        context: PipelineContext,
    ) -> str | None:
        source = source_table.qualified_name_sql()
        columns = source_table.column_names()

        if context.account_id is not None:
            if "account_id" not in columns:
                raise PipelineError(
                    f"Cannot scope {source} by account_id: the source table does not "
                    f"include an account_id column. Add account_id to the source table "
                    f"metadata or run this pipeline without account_id in context."
                )
            return generate_ident_is_literal("account_id", context.account_id)

        if context.user_id is not None:
            if "user_id" not in columns:
                raise PipelineError(
                    f"Cannot scope {source} by user_id: the source table does not "
                    f"include a user_id column. Add user_id to the source table "
                    f"metadata or run this pipeline without user_id in context."
                )
            return generate_ident_is_literal("user_id", context.user_id)

        return None

    def _incremental_anti_join_applicable(self) -> bool:
        """True when load should exclude source rows already present in the target."""
        if self.on is None or self.source_column is None:
            return False
        source_columns = set(self.source_table_metadata.column_names())
        target_columns = set(self.table_metadata.column_names())
        return self.source_column in source_columns and self.on in target_columns

    def _extra_source_where(self, column_prefix: str) -> str | None:
        """Optional SQL predicate on the source row.

        ``column_prefix`` is empty or an alias plus a dot (``_inc_src.``).
        """
        del column_prefix
        return None

    def _load_records(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        """Load records from the source table into a Polars DataFrame."""
        source = self.source_table_metadata.qualified_name_sql()
        if not db_client.table_exists(self.source_table_metadata):
            self.logger.warning(
                f"[{self.name}] Source table {source} does not exist; using empty frame."
            )
            return pl.DataFrame()
        context.progress_update(f"Reading records from {source}...")

        if self._incremental_anti_join_applicable():
            return self._load_records_with_anti_join(db_client, context, after_key=after_key)

        where = self._context_where_clause(self.source_table_metadata, context)
        extra_where = self._extra_source_where("")
        if extra_where:
            where = f"({where}) AND ({extra_where})" if where else extra_where
        order_by: str | None = None
        limit: int | None = None
        if self.batch_size is not None:
            order_column = self._batch_order_column()
            order_by = quote_ident(order_column)
            limit = self.batch_size
            if after_key is not None:
                key_clause = f"{quote_ident(order_column)} > {quote_literal(after_key)}"
                where = f"({where}) AND {key_clause}" if where else key_clause

        return db_client.read(
            self.source_table_metadata,
            columns=self.source_columns,
            where=where,
            order_by=order_by,
            limit=limit,
            as_polars=True,
        )

    def _load_records_with_anti_join(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        """Skip source rows whose incremental key already exists in the target.

        Uses ``NOT EXISTS`` matched on the target primary join key only (no
        extra account predicate on the target). With ``ORDER BY`` + ``LIMIT``,
        that shape lets Postgres nest-loop from an account/game index and probe
        the target PK — unlike ``LEFT JOIN … ORDER BY pk``, which often merge-
        joins both global primary keys and filters ``account_id`` too late.
        """
        assert self.on is not None and self.source_column is not None
        source_q = self.source_table_metadata.qualified_name_sql()
        target_q = self.table_metadata.qualified_name_sql()
        src_alias = "_inc_src"
        tgt_alias = "_inc_tgt"
        on_col = quote_ident(self.on)
        source_col = quote_ident(self.source_column)

        if self.source_columns:
            select_cols = ", ".join(f"{src_alias}.{quote_ident(c)}" for c in self.source_columns)
        else:
            select_cols = f"{src_alias}.*"

        where_parts: list[str] = []
        source_where = self._context_where_clause(self.source_table_metadata, context)
        if source_where:
            where_parts.append(f"({src_alias}.{source_where})")
        extra_where = self._extra_source_where(f"{src_alias}.")
        if extra_where:
            where_parts.append(extra_where)
        where_parts.append(
            f"NOT EXISTS (SELECT 1 FROM {target_q} AS {tgt_alias} "
            f"WHERE {tgt_alias}.{on_col} = {src_alias}.{source_col})"
        )

        order_by: str | None = None
        limit: int | None = None
        if self.batch_size is not None:
            order_column = self._batch_order_column()
            order_by = f"{src_alias}.{quote_ident(order_column)}"
            limit = self.batch_size
            if after_key is not None:
                where_parts.append(
                    f"{src_alias}.{quote_ident(order_column)} > {quote_literal(after_key)}"
                )

        sql = f"SELECT {select_cols}\nFROM {source_q} AS {src_alias}\nWHERE {' AND '.join(where_parts)}"
        if order_by:
            sql += f"\nORDER BY {order_by}"
        if limit is not None:
            sql += f"\nLIMIT {limit}"
        sql += ";"

        rows = db_client.engine.execute_parameterized_query(sql, {})
        return _rows_to_polars_dataframe(
            rows,
            self.source_table_metadata,
            columns=self.source_columns,
        )


class StorageToTableStep(LoadToDatabaseStep):
    """
    Load data from object storage into a table.

    Args:
        storage_path: Key prefix to load from. Interpretation depends on ``recursive``:
            - ``recursive=False``: must be a single object key (e.g. ``data/file.jsonl``).
            - ``recursive=True``: all matching objects under the prefix are loaded.
        file_type: File format to load (also used as the required suffix, e.g. ``.jsonl``).
        quarantine_path: When set, objects that fail to load or whose batch fails to save
            are moved here, preserving relative paths under ``storage_path``.
        glob_pattern: Optional regex applied to each candidate key (POSIX form).
    """

    PRE_LOAD_TRANSFORMATIONS: ClassVar[list[DataFrameTransformation]] = [
        CastToDatetimeTransformation(columns=["_ingestion_ts"]),
    ]

    def __init__(
        self,
        name: str,
        storage_path: str,
        file_type: FileType,
        data_class: type[TableDataClass],
        transformations: list[DataFrameTransformation] = [],
        *,
        recursive: bool = True,
        glob_pattern: str | None = None,
        quarantine_path: str | None = None,
        storage: ObjectStorage | None = None,
        loading_strategy: LoadingStrategy,
        merge_strategy: MergeStrategy | None = None,
        cascade: bool | None = None,
        match_condition: str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            data_class=data_class,
            transformations=self.PRE_LOAD_TRANSFORMATIONS + transformations,
            loading_strategy=loading_strategy,
            merge_strategy=merge_strategy,
            cascade=cascade,
            match_condition=match_condition,
        )
        self.storage_path = storage_path.strip("/")
        self.recursive = recursive
        self.glob_pattern = glob_pattern
        self.quarantine_path = quarantine_path.strip("/") if quarantine_path else None
        self._storage = storage
        self.file_type = file_type
        self.file_loader: FileLoader = FileLoaderFactory.get_loader(file_type, logger=self.logger)
        self._loaded_keys: list[str] = []

    def _get_storage(self) -> ObjectStorage:
        return self._storage if self._storage is not None else get_raw_storage()

    def _resolve_storage_paths(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        """
        Override when ``storage_path`` or ``quarantine_path`` depend on runtime context.

        Defaults to values set in ``__init__``. Subclasses typically set both paths
        together (e.g. ingested source + failed quarantine for the same account).
        """

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        """
        Load, transform, and save; quarantine source objects on load or save failure.

        Per-object load failures quarantine that key only. Transform/save failures
        quarantine all keys recorded in ``_loaded_keys``.
        """
        self._resolve_storage_paths(db_client, context)
        self._loaded_keys = []
        try:
            super().run(db_client, context)
        except Exception:
            self._quarantine_keys(self._loaded_keys)
            raise

    def _relative_key(self, source_key: str) -> str:
        return ObjectStorage.relative_key_under(source_key, self.storage_path)

    def _quarantine_destination_key(self, source_key: str) -> str:
        assert self.quarantine_path is not None
        relative = self._relative_key(source_key)
        destination = ObjectStorage.resolve_key(self.quarantine_path, relative)
        storage = self._get_storage()
        if storage.exists(destination):
            destination = ObjectStorage.resolve_key(
                self.quarantine_path,
                ObjectStorage.unique_key_variant(relative, uuid4().hex),
            )
        return destination

    def _quarantine_keys(self, keys: list[str]) -> None:
        if self.quarantine_path is None:
            return
        storage = self._get_storage()
        for key in keys:
            destination = self._quarantine_destination_key(key)
            try:
                storage.move_verified(key, destination, overwrite=False)
                self.logger.warning(f"[{self.name}] Quarantined {key} -> {destination}.")
            except Exception as e:
                self.logger.error(f"[{self.name}] Failed to quarantine {key}: {e}")

    def _load_records(self, db_client: DatabaseClient, context: PipelineContext) -> pl.DataFrame:
        """Load records from storage into a Polars DataFrame."""
        storage = self._get_storage()
        keys = storage.list_keys(
            self.storage_path,
            recursive=self.recursive,
            suffix=self.file_type.value,
            glob_pattern=self.glob_pattern,
        )

        if not keys:
            empty_msg = (
                f"[{self.name}] No objects found at {self.storage_path} "
                f"(recursive={self.recursive}, suffix=.{self.file_type.value}, "
                f"glob_pattern={self.glob_pattern!r})."
            )
            context.progress_pop()
            if self.loading_strategy == LoadingStrategy.OVERWRITE:
                self.logger.warning(empty_msg)
                context.progress_warning("No files found to extract records from.")
            else:
                self.logger.info(empty_msg)
                context.progress_update("No files found to extract records from.")
            return pl.DataFrame()

        file_total = len(keys)
        context.progress_update(f"Found {file_total} file{'s' if file_total != 1 else ''} to load.")
        records: list[dict] = []
        for file_index, key in enumerate(keys, start=1):
            context.progress_update(f"Loading file {file_index}/{file_total}...")
            self.logger.info(f"[{self.name}] Loading {key}.")
            try:
                file_records = self.file_loader.load_key(storage, key)
            except Exception as e:
                self.logger.warning(f"[{self.name}] Failed to load {key}: {e}")
                self._quarantine_keys([key])
                continue
            self.logger.info(f"[{self.name}] Loaded {len(file_records)} records from {key}.")

            try:
                ingestion_ts = get_current_datetime()
                for record in file_records:
                    record["_source_file"] = key
                    record["_ingestion_ts"] = ingestion_ts
                records.extend(file_records)
                self._loaded_keys.append(key)
                context.loaded_storage_keys.append(key)
                self.logger.info(f"[{self.name}] Added metadata to {key}.")
            except Exception as e:
                self.logger.warning(f"[{self.name}] Failed to add metadata to {key}: {e}")
                self._quarantine_keys([key])
        self.logger.info(f"[{self.name}] Loaded {len(records)} records from {len(keys)} keys.")
        context.progress_update(
            f"Loaded {len(records)} record{'s' if len(records) != 1 else ''}. "
            f"Processed {len(self._loaded_keys)}/{len(keys)} file{'s' if len(self._loaded_keys) != 1 else ''} successfully."
        )

        df = pl.DataFrame(records)
        return df


class StreamToTableStep(LoadToDatabaseStep):
    """
    Load data from one or more open text streams into a table.

    Parsing is delegated to a :class:`FileLoader`; this step only iterates
    streams, collects ``list[dict]`` records, and hands them to the shared
    transform/save path on :class:`LoadToDatabaseStep`.

    Args:
        streams: Text streams to parse, each with an optional source name for
            error messages and ``_source_name`` record metadata. Override
            ``_resolve_streams`` to supply or open streams at runtime (e.g.
            after an HTTP fetch).
        file_type: File format to parse (selects the :class:`FileLoader`).
    """

    PRE_LOAD_TRANSFORMATIONS: ClassVar[list[DataFrameTransformation]] = [
        CastToDatetimeTransformation(columns=["_ingestion_ts"]),
    ]

    def __init__(
        self,
        name: str,
        file_type: FileType,
        data_class: type[TableDataClass],
        transformations: list[DataFrameTransformation] = [],
        *,
        streams: list[TextStreamSource] | None = None,
        loading_strategy: LoadingStrategy,
        merge_strategy: MergeStrategy | None = None,
        cascade: bool | None = None,
        match_condition: str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            data_class=data_class,
            transformations=self.PRE_LOAD_TRANSFORMATIONS + transformations,
            loading_strategy=loading_strategy,
            merge_strategy=merge_strategy,
            cascade=cascade,
            match_condition=match_condition,
        )
        self.streams = list(streams or [])
        self.file_type = file_type
        self.file_loader: FileLoader = FileLoaderFactory.get_loader(file_type, logger=self.logger)

    def _resolve_streams(
        self, db_client: DatabaseClient, context: PipelineContext
    ) -> list[TextStreamSource]:
        """
        Override when streams depend on runtime context.

        Defaults to ``streams`` set in ``__init__``. Subclasses typically open
        or fetch streams here (e.g. ``StringIO(response.text)`` per URL).
        """
        return self.streams

    def _load_records(self, db_client: DatabaseClient, context: PipelineContext) -> pl.DataFrame:
        """Load records from text streams into a Polars DataFrame."""
        sources = self._resolve_streams(db_client, context)

        if not sources:
            self.logger.warning(f"[{self.name}] No text streams configured.")
            context.progress_pop()
            context.progress_warning("No streams to extract records from.")
            return pl.DataFrame()

        stream_total = len(sources)
        context.progress_update(
            f"Found {stream_total} stream{'s' if stream_total != 1 else ''} to load."
        )
        records: list[dict] = []
        loaded_count = 0
        for stream_index, source in enumerate(sources, start=1):
            label = source.source_name or f"stream {stream_index}"
            context.progress_update(f"Loading stream {stream_index}/{stream_total}...")
            self.logger.info(f"[{self.name}] Loading {label}.")
            try:
                file_records = self.file_loader.load_source(source)
            except Exception as e:
                self.logger.warning(f"[{self.name}] Failed to load {label}: {e}")
                continue
            self.logger.info(f"[{self.name}] Loaded {len(file_records)} records from {label}.")

            try:
                ingestion_ts = get_current_datetime()
                for record in file_records:
                    record["_source_name"] = source.source_name
                    record["_ingestion_ts"] = ingestion_ts
                records.extend(file_records)
                loaded_count += 1
                self.logger.info(f"[{self.name}] Added metadata to {label}.")
            except Exception as e:
                self.logger.warning(f"[{self.name}] Failed to add metadata to {label}: {e}")

        self.logger.info(
            f"[{self.name}] Loaded {len(records)} records from {stream_total} stream(s)."
        )
        context.progress_update(
            f"Loaded {len(records)} record{'s' if len(records) != 1 else ''}. "
            f"Processed {loaded_count}/{stream_total} stream{'s' if stream_total != 1 else ''} successfully."
        )

        return pl.DataFrame(records)
