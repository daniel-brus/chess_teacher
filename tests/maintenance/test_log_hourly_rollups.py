"""Tests for log analytics rollup transformations and helpers."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock

import polars as pl
import pytest

from chess_teacher.maintenance.dataclasses import ExceptionHourlyCount, LogLevelHourlyCount
from chess_teacher.maintenance.log_paths import (
    PROCESSED_LOG_STORAGE_PREFIX,
    log_source_hostname,
    log_source_hostname_sql,
    parse_closed_log_hostname,
)
from chess_teacher.maintenance.pipeline_steps import (
    AggregateExceptionHourlyStep,
    AggregateLogLevelHourlyStep,
    DeleteOldS3LogFilesStep,
    LoadRawLogsStep,
)
from chess_teacher.maintenance.transformations import (
    NO_EXC_TYPE_LABEL,
    AggregateExceptionHourlyTransformation,
    AggregateLogLevelHourlyTransformation,
)
from chess_teacher.utils.general_utils import quote_ident
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext

_SOURCE_FILE = "logs/python/buffer/closed/2026/06/07/pod-a/app-120000Z.log"
_BUCKET_START = datetime(2026, 6, 7, 12, 0, tzinfo=UTC)


class TestLogStorageHostname:
    def test_relative_closed_log_key(self) -> None:
        assert (
            LoadRawLogsStep.relative_closed_log_key(_SOURCE_FILE)
            == "2026/06/07/pod-a/app-120000Z.log"
        )

    def test_parse_closed_log_hostname(self) -> None:
        assert LoadRawLogsStep.parse_closed_log_hostname(_SOURCE_FILE) == "pod-a"

    def test_parse_closed_log_hostname_unknown(self) -> None:
        assert (
            LoadRawLogsStep.parse_closed_log_hostname("logs/python/quarantine/bad.log") == "unknown"
        )

    def test_parse_closed_log_path_date(self) -> None:
        relative = LoadRawLogsStep.relative_closed_log_key(_SOURCE_FILE)
        assert DeleteOldS3LogFilesStep.parse_closed_log_path_date(relative) == date(2026, 6, 7)


class TestAggregateLogLevelHourlyTransformation:
    def test_aggregates_rows_into_hourly_counts(self) -> None:
        df = pl.DataFrame({
            "ts": [
                datetime(2026, 6, 7, 12, 30, tzinfo=UTC),
                datetime(2026, 6, 7, 12, 45, tzinfo=UTC),
                datetime(2026, 6, 7, 13, 5, tzinfo=UTC),
            ],
            "environment": ["test", "test", "test"],
            "level": ["INFO", "INFO", "ERROR"],
            "logger": ["chess_teacher.foo", "chess_teacher.foo", "chess_teacher.foo"],
            "source_file": [_SOURCE_FILE, _SOURCE_FILE, _SOURCE_FILE],
        })

        result = AggregateLogLevelHourlyTransformation().transform(df)

        assert result.height == 2
        info_row = result.filter(pl.col("level") == "INFO").row(0, named=True)
        assert info_row["log_count"] == 2
        assert info_row["hostname"] == "pod-a"
        assert info_row["bucket_start"] == _BUCKET_START

        error_row = result.filter(pl.col("level") == "ERROR").row(0, named=True)
        assert error_row["log_count"] == 1
        assert error_row["bucket_start"] == datetime(2026, 6, 7, 13, 0, tzinfo=UTC)

    def test_empty_frame_returns_empty_schema(self) -> None:
        result = AggregateLogLevelHourlyTransformation().transform(pl.DataFrame())
        assert result.height == 0
        assert "log_count" in result.columns


class TestAggregateExceptionHourlyTransformation:
    def test_aggregates_exception_rows(self) -> None:
        df = pl.DataFrame({
            "ts": [
                datetime(2026, 6, 7, 12, 10, tzinfo=UTC),
                datetime(2026, 6, 7, 12, 20, tzinfo=UTC),
                datetime(2026, 6, 7, 12, 30, tzinfo=UTC),
            ],
            "environment": ["test", "test", "test"],
            "level": ["ERROR", "ERROR", "WARNING"],
            "exc_type": ["DatabaseError", "DatabaseError", None],
        })

        result = AggregateExceptionHourlyTransformation().transform(df)

        assert result.height == 2
        db_row = result.filter(pl.col("exc_type") == "DatabaseError").row(0, named=True)
        assert db_row["exception_count"] == 2
        assert db_row["level"] == "ERROR"
        assert db_row["bucket_start"] == _BUCKET_START

        warning_row = result.filter(pl.col("level") == "WARNING").row(0, named=True)
        assert warning_row["exception_count"] == 1
        assert warning_row["exc_type"] == NO_EXC_TYPE_LABEL

    def test_aggregates_rows_without_exc_type_column(self) -> None:
        df = pl.DataFrame({
            "ts": [datetime(2026, 6, 7, 12, 10, tzinfo=UTC)],
            "environment": ["test"],
            "level": ["ERROR"],
        })
        result = AggregateExceptionHourlyTransformation().transform(df)
        assert result.height == 1
        assert result["exc_type"][0] == NO_EXC_TYPE_LABEL
        assert result["exception_count"][0] == 1

    def test_empty_frame_returns_empty_schema(self) -> None:
        result = AggregateExceptionHourlyTransformation().transform(pl.DataFrame())
        assert result.height == 0
        assert "exception_count" in result.columns


def _assert_grouped_sql(
    step: AggregateLogLevelHourlyStep | AggregateExceptionHourlyStep,
    window: str,
) -> None:
    captured: list[str] = []

    def execute(sql: str, params: dict[str, object]) -> list[dict[str, object]]:
        del params
        captured.append(sql)
        return []

    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.engine.execute_parameterized_query.side_effect = execute
    frame = step._load_records(db_client, PipelineContext())
    assert frame.height == 0
    assert captured == [step.aggregation_sql(window)]
    assert re.search(r"\bmsg\b", captured[0]) is None
    assert re.search(r"\btraceback\b", captured[0]) is None


class TestHourlyAggregationSql:
    def test_log_level_sql_groups_small_columns_and_matches_hostname_parser(self) -> None:
        sql = AggregateLogLevelHourlyStep().aggregation_sql("2026-06-01T00:00:00+00:00")
        assert "GROUP BY 1, 2, 3, 4, 5" in sql
        for column in ("bucket_start", "environment", "level", "logger", "hostname", "log_count"):
            assert quote_ident(column) in sql
        assert re.search(r"\bmsg\b", sql) is None
        assert re.search(r"\btraceback\b", sql) is None
        assert log_source_hostname_sql(quote_ident("source_file")) in sql

        closed = "logs/python/buffer/closed/2026/06/07/pod-a/app-120000Z.log"
        processed = "logs/python/buffer/processed/2026/06/07/pod-b/app-120000Z.log"
        other = "logs/python/quarantine/bad.log"
        invalid_date = "logs/python/buffer/closed/2026/13/07/pod-a/app.log"
        assert log_source_hostname(closed) == parse_closed_log_hostname(closed)
        assert log_source_hostname(other) == parse_closed_log_hostname(other) == "unknown"
        assert log_source_hostname(invalid_date) == parse_closed_log_hostname(invalid_date)
        assert log_source_hostname(processed) == parse_closed_log_hostname(
            processed, prefix=PROCESSED_LOG_STORAGE_PREFIX
        )
        assert log_source_hostname(processed) == "pod-b"

    def test_exception_sql_groups_small_columns(self) -> None:
        sql = AggregateExceptionHourlyStep().aggregation_sql("2026-06-01T00:00:00+00:00")
        assert "GROUP BY 1, 2, 3, 4" in sql
        for column in ("bucket_start", "environment", "level", "exc_type", "exception_count"):
            assert quote_ident(column) in sql
        assert re.search(r"\bmsg\b", sql) is None
        assert re.search(r"\btraceback\b", sql) is None
        assert "'WARNING'" in sql and "'ERROR'" in sql and "'CRITICAL'" in sql

    def test_load_records_sends_the_grouped_sql(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fixed_now = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(
            "chess_teacher.maintenance.pipeline_steps.get_current_datetime",
            lambda: fixed_now,
        )
        window = (fixed_now - timedelta(days=7)).isoformat()
        _assert_grouped_sql(AggregateLogLevelHourlyStep(), window)
        _assert_grouped_sql(AggregateExceptionHourlyStep(), window)


class TestAnalyticsTableMetadataSync:
    def test_log_level_hourly_count_metadata_sync(self) -> None:
        LogLevelHourlyCount.assert_metadata_sync()

    def test_exception_hourly_count_metadata_sync(self) -> None:
        ExceptionHourlyCount.assert_metadata_sync()
