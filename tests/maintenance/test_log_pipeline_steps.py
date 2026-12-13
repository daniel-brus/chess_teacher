"""Tests for maintenance log ingestion pipeline steps."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from unittest.mock import MagicMock

import polars as pl
import pytest

from chess_teacher.maintenance.dataclasses import RawLog, WarningErrorLog
from chess_teacher.maintenance.pipeline_steps import (
    DeleteOldS3LogFilesStep,
    LoadRawLogsStep,
    LogSegmentLoadError,
    PromoteWarningErrorLogsStep,
)
from chess_teacher.maintenance.transformations import (
    FilterWarningErrorLevelsTransformation,
    ParseLogTimestampColumnsTransformation,
)
from chess_teacher.utils.db.client import WriteResult, WriteStrategy
from chess_teacher.utils.general_utils import quote_ident
from chess_teacher.utils.object_storage.filesystem import FilesystemObjectStorage
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult


def _log_line(
    *,
    log_id: str,
    level: str = "INFO",
    msg: str = "hello",
) -> dict[str, str]:
    return {
        "ts": "2026-06-07T12:00:00+00:00",
        "level": level,
        "logger": "test.logger",
        "msg": msg,
        "log_id": log_id,
        "environment": "test",
    }


def _closed_log_key(
    *,
    year: int = 2026,
    month: int = 6,
    day: int = 7,
    hostname: str = "test-host",
    filename: str = "app-120000Z.log",
) -> str:
    return f"{LoadRawLogsStep.CLOSED_LOG_STORAGE_PREFIX}/{year:04d}/{month:02d}/{day:02d}/{hostname}/{filename}"


def _processed_log_key(
    *,
    year: int = 2026,
    month: int = 6,
    day: int = 7,
    hostname: str = "test-host",
    filename: str = "app-120000Z.log",
) -> str:
    return (
        f"{LoadRawLogsStep.PROCESSED_LOG_STORAGE_PREFIX}/"
        f"{year:04d}/{month:02d}/{day:02d}/{hostname}/{filename}"
    )


class TestLogStorageHelpers:
    def test_parse_closed_log_path_date(self) -> None:
        relative = "2026/06/07/test-host/app-120000Z.log"
        assert DeleteOldS3LogFilesStep.parse_closed_log_path_date(relative) == date(2026, 6, 7)

    def test_parse_closed_log_path_date_invalid(self) -> None:
        assert DeleteOldS3LogFilesStep.parse_closed_log_path_date("bad/path.log") is None

    def test_processed_key_for_closed(self) -> None:
        closed = _closed_log_key()
        assert LoadRawLogsStep.processed_key_for_closed(closed) == _processed_log_key()


class TestLogTransformations:
    def test_parse_log_timestamp_columns(self) -> None:
        df = pl.DataFrame({"ts": ["2026-06-07T12:00:00+00:00"], "level": ["INFO"]})
        result = ParseLogTimestampColumnsTransformation().transform(df)
        assert result.schema["ts"] == pl.Datetime(time_zone="UTC")

    def test_filter_warning_error_levels(self) -> None:
        df = pl.DataFrame({
            "level": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            "log_id": ["a", "b", "c", "d", "e"],
        })
        result = FilterWarningErrorLevelsTransformation().transform(df)
        assert result["level"].to_list() == ["WARNING", "ERROR", "CRITICAL"]


class TestLoadRawLogsStep:
    def test_loads_log_files_into_dataframe(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        storage = isolate_raw_storage
        key = _closed_log_key()
        payload = json.dumps(_log_line(log_id="log-1")) + "\n"
        storage.write_bytes(key, payload.encode("utf-8"))

        db_client = MagicMock()
        db_client.table_exists.return_value = False

        saved: list[pl.DataFrame] = []

        def capture_save(
            _db_client: MagicMock,
            _table_metadata: object,
            data: pl.DataFrame,
        ) -> WriteResult:
            saved.append(data)
            return WriteResult(strategy=WriteStrategy.INSERT_IGNORE, rows_inserted=data.height)

        step = LoadRawLogsStep(storage=storage)
        monkeypatch.setattr(step, "_save_records", capture_save)
        step.run(db_client, PipelineContext())

        assert len(saved) == 1
        assert saved[0].height == 1
        assert saved[0]["log_id"][0] == "log-1"
        assert saved[0]["source_file"][0] == key

    def test_skips_and_moves_already_loaded_segments(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        storage = isolate_raw_storage
        stale_key = _closed_log_key(filename="old.log")
        new_key = _closed_log_key(filename="new.log")
        storage.write_bytes(stale_key, (json.dumps(_log_line(log_id="old")) + "\n").encode())
        storage.write_bytes(new_key, (json.dumps(_log_line(log_id="new")) + "\n").encode())

        db_client = MagicMock()
        db_client.table_exists.return_value = True
        db_client.engine.execute_parameterized_query.return_value = [{"source_file": stale_key}]
        saved: list[pl.DataFrame] = []

        def capture_save(
            _db_client: MagicMock,
            _table_metadata: object,
            data: pl.DataFrame,
        ) -> WriteResult:
            saved.append(data)
            return WriteResult(strategy=WriteStrategy.INSERT_IGNORE, rows_inserted=data.height)

        step = LoadRawLogsStep(storage=storage)
        monkeypatch.setattr(step, "_save_records", capture_save)
        step.run(db_client, PipelineContext())

        assert len(saved) == 1
        assert saved[0]["log_id"][0] == "new"
        assert storage.read_bytes(stale_key) is None
        assert storage.read_bytes(LoadRawLogsStep.processed_key_for_closed(stale_key)) is not None
        assert storage.read_bytes(new_key) is None
        assert storage.read_bytes(LoadRawLogsStep.processed_key_for_closed(new_key)) is not None

    def test_moves_segments_to_processed_after_successful_run(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        storage = isolate_raw_storage
        key = _closed_log_key()
        storage.write_bytes(key, (json.dumps(_log_line(log_id="log-1")) + "\n").encode())

        db_client = MagicMock()
        db_client.table_exists.return_value = False
        db_client.ensure_metadata.return_value = None

        step = LoadRawLogsStep(storage=storage)
        monkeypatch.setattr(
            step,
            "_save_records",
            lambda *_args, **_kwargs: WriteResult(
                strategy=WriteStrategy.INSERT_IGNORE, rows_inserted=1
            ),
        )
        step.run(db_client, PipelineContext())

        processed = LoadRawLogsStep.processed_key_for_closed(key)
        assert storage.read_bytes(key) is None
        assert storage.read_bytes(processed) is not None

    def test_quarantines_unparseable_file(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
    ) -> None:
        storage = isolate_raw_storage
        key = _closed_log_key(filename="bad.log")
        storage.write_bytes(key, b"not json\n")

        db_client = MagicMock()
        db_client.table_exists.return_value = False

        step = LoadRawLogsStep(storage=storage)
        with pytest.raises(LogSegmentLoadError):
            step.run(db_client, PipelineContext())

        quarantined = storage.list_keys(
            LoadRawLogsStep.QUARANTINE_LOG_STORAGE_PREFIX, recursive=True
        )
        assert len(quarantined) == 1
        assert storage.read_bytes(key) is None

    def test_inserts_each_segment_before_loading_the_next(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        storage = isolate_raw_storage
        first = _closed_log_key(filename="a-first.log")
        second = _closed_log_key(filename="b-second.log")
        storage.write_bytes(first, (json.dumps(_log_line(log_id="first")) + "\n").encode())
        storage.write_bytes(second, (json.dumps(_log_line(log_id="second")) + "\n").encode())
        first_processed = LoadRawLogsStep.processed_key_for_closed(first)
        second_processed = LoadRawLogsStep.processed_key_for_closed(second)
        saved_ids: list[str] = []
        processed_during_save: list[tuple[bool, bool]] = []

        def capture_save(
            _db_client: MagicMock,
            _table_metadata: object,
            data: pl.DataFrame,
        ) -> WriteResult:
            saved_ids.append(data["log_id"][0])
            processed_during_save.append((
                storage.read_bytes(first_processed) is not None,
                storage.read_bytes(second_processed) is not None,
            ))
            return WriteResult(strategy=WriteStrategy.INSERT_IGNORE, rows_inserted=1)

        db_client = MagicMock()
        db_client.table_exists.return_value = False
        step = LoadRawLogsStep(storage=storage)
        monkeypatch.setattr(step, "_save_records", capture_save)
        step.run(db_client, PipelineContext())

        assert saved_ids == ["first", "second"]
        assert processed_during_save[0] == (False, False)
        assert processed_during_save[1] == (True, False)
        assert storage.read_bytes(second_processed) is not None

    def test_failing_second_segment_is_quarantined_and_step_fails(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        storage = isolate_raw_storage
        first = _closed_log_key(filename="a-first.log")
        second = _closed_log_key(filename="b-second.log")
        storage.write_bytes(first, (json.dumps(_log_line(log_id="first")) + "\n").encode())
        storage.write_bytes(second, (json.dumps(_log_line(log_id="second")) + "\n").encode())
        saved_ids: list[str] = []

        def capture_save(
            _db_client: MagicMock,
            _table_metadata: object,
            data: pl.DataFrame,
        ) -> WriteResult:
            saved_ids.append(data["log_id"][0])
            if data["log_id"][0] == "second":
                raise RuntimeError("db down")
            return WriteResult(strategy=WriteStrategy.INSERT_IGNORE, rows_inserted=1)

        db_client = MagicMock()
        db_client.table_exists.return_value = False
        step = LoadRawLogsStep(storage=storage)
        monkeypatch.setattr(step, "_save_records", capture_save)
        result = step.execute(db_client, PipelineContext())

        assert saved_ids == ["first", "second"]
        assert result.result == PipelineResult.FAILURE
        assert storage.read_bytes(LoadRawLogsStep.processed_key_for_closed(first)) is not None
        assert storage.read_bytes(second) is None
        quarantined = storage.list_keys(
            LoadRawLogsStep.QUARANTINE_LOG_STORAGE_PREFIX, recursive=True
        )
        assert len(quarantined) == 1
        assert storage.read_bytes(LoadRawLogsStep.processed_key_for_closed(second)) is None

    def test_already_loaded_query_is_scoped_to_listed_keys(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            "chess_teacher.maintenance.pipeline_steps._ALREADY_LOADED_CHUNK_SIZE",
            1,
        )
        keys = [_closed_log_key(filename="a.log"), _closed_log_key(filename="b.log")]
        calls: list[tuple[str, dict[str, str]]] = []

        def execute(sql: str, params: dict[str, str]) -> list[dict[str, str]]:
            calls.append((sql, params))
            return []

        db_client = MagicMock()
        db_client.table_exists.return_value = True
        db_client.engine.execute_parameterized_query.side_effect = execute

        found = LoadRawLogsStep()._already_loaded_source_files(db_client, keys)

        assert found == set()
        assert len(calls) == 2
        seen: list[str] = []
        for sql, params in calls:
            assert "DISTINCT" not in sql.upper()
            assert "WHERE" in sql and "IN (" in sql
            seen.extend(params.values())
        assert seen == keys


class TestPromoteWarningErrorLogsStep:
    def test_promotes_warning_and_error_rows(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        rows = []
        for log_id, level in [("info-1", "INFO"), ("warn-1", "WARNING"), ("err-1", "ERROR")]:
            row = _log_line(log_id=log_id, level=level)
            row["source_file"] = "logs/python/buffer/closed/2026/06/07/host/app.log"
            row["loaded_at"] = datetime(2026, 6, 7, 12, 0, tzinfo=UTC)
            row["ts"] = datetime(2026, 6, 7, 12, 0, tzinfo=UTC)
            rows.append(row)
        source_df = pl.DataFrame(rows)

        db_client = MagicMock()
        db_client.ensure_metadata.return_value = None
        db_client.table_exists.return_value = True
        db_client.engine.execute_parameterized_query.return_value = []

        step = PromoteWarningErrorLogsStep()
        step._incremental_filter.db_client = db_client

        saved_frames: list[pl.DataFrame] = []

        def capture_save(
            _db_client: MagicMock,
            _table_metadata: object,
            data: pl.DataFrame,
        ) -> WriteResult:
            saved_frames.append(data)
            return WriteResult(strategy=WriteStrategy.INSERT_IGNORE, rows_inserted=data.height)

        monkeypatch.setattr(step, "_load_records", lambda _db, _ctx: source_df)
        monkeypatch.setattr(step, "_save_records", capture_save)

        step.run(db_client, PipelineContext())

        assert len(saved_frames) == 1
        assert saved_frames[0].height == 2
        assert set(saved_frames[0]["log_id"].to_list()) == {"warn-1", "err-1"}

    def test_sql_filters_levels_before_the_anti_join(self) -> None:
        captured: list[str] = []

        def execute(sql: str, params: dict[str, object]) -> list[dict[str, str]]:
            del params
            captured.append(sql)
            if "'INFO'" in sql:
                return [
                    {"log_id": "info-1", "level": "INFO"},
                    {"log_id": "warn-1", "level": "WARNING"},
                ]
            if all(level in sql for level in ("WARNING", "ERROR", "CRITICAL")):
                return [{"log_id": "warn-1", "level": "WARNING"}]
            return [{"log_id": "info-1", "level": "INFO"}]

        db_client = MagicMock()
        db_client.table_exists.return_value = True
        db_client.engine.execute_parameterized_query.side_effect = execute

        frame = PromoteWarningErrorLogsStep()._load_records(db_client, PipelineContext())

        sql = captured[0]
        where_sql = sql.split("WHERE", 1)[1]
        assert where_sql.index(quote_ident("level")) < where_sql.index("NOT EXISTS")
        assert "'INFO'" not in sql
        assert frame["level"].to_list() == ["WARNING"]


class TestDeleteOldS3LogFilesStep:
    def test_deletes_old_processed_and_closed_log_files(
        self,
        isolate_raw_storage: FilesystemObjectStorage,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        storage = isolate_raw_storage
        old_processed = _processed_log_key(year=2020, month=1, day=1)
        recent_processed = _processed_log_key(year=2026, month=6, day=7)
        old_closed = _closed_log_key(year=2020, month=1, day=1, filename="orphan.log")
        recent_closed = _closed_log_key(year=2026, month=6, day=7, filename="pending.log")
        for key in (old_processed, recent_processed, old_closed, recent_closed):
            storage.write_bytes(key, b"{}\n")

        fixed_now = datetime(2026, 6, 7, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(
            "chess_teacher.maintenance.pipeline_steps.get_current_datetime",
            lambda: fixed_now,
        )

        step = DeleteOldS3LogFilesStep(storage=storage)
        step.run(MagicMock(), PipelineContext())

        assert storage.read_bytes(old_processed) is None
        assert storage.read_bytes(old_closed) is None
        assert storage.read_bytes(recent_processed) is not None
        assert storage.read_bytes(recent_closed) is not None


class TestTableMetadataSync:
    def test_raw_log_metadata_sync(self) -> None:
        RawLog.assert_metadata_sync()

    def test_warning_error_log_metadata_sync(self) -> None:
        WarningErrorLog.assert_metadata_sync()
