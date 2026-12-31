"""Empty incremental loads and staged optional columns stay off WARNING."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import polars as pl
import pytest

from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.moves import MoveCharacteristics
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext
from chess_teacher.utils.pipeline_utils.pipeline_steps import LoadingStrategy, TransformStep
from chess_teacher.utils.pipeline_utils.transformations import (
    CastDataTypeTransformation,
    FilterColumnsTransformation,
)


def _cheap_move_characteristics_frame() -> pl.DataFrame:
    metadata = MoveCharacteristics.get_metadata()
    required = set(metadata.required_load_columns())
    values: dict[str, list[object]] = {}
    for column in metadata.columns:
        if column.name not in required:
            continue
        dtype = column.polars_dtype()
        if dtype == pl.Utf8:
            values[column.name] = [f"{column.name}-1"]
        elif dtype == pl.Boolean:
            values[column.name] = [False]
        else:
            values[column.name] = [0]
    return pl.DataFrame(values)


def test_empty_merge_source_logs_info_not_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    step = TransformStep(
        name="EmptyMerge",
        source_data_class=Game,
        target_data_class=Game,
        loading_strategy=LoadingStrategy.MERGE,
    )
    with caplog.at_level(logging.INFO):
        step._process_loaded_frame(MagicMock(), PipelineContext(), pl.DataFrame())

    messages = [record.getMessage() for record in caplog.records]
    assert any("Source returned no rows; nothing to load, skipping." in msg for msg in messages)
    assert not any(
        record.levelno >= logging.WARNING and "Source returned no rows" in record.getMessage()
        for record in caplog.records
    )


def test_empty_overwrite_source_still_warns(caplog: pytest.LogCaptureFixture) -> None:
    step = TransformStep(
        name="EmptyOverwrite",
        source_data_class=Game,
        target_data_class=Game,
        loading_strategy=LoadingStrategy.OVERWRITE,
    )
    with caplog.at_level(logging.INFO):
        step._process_loaded_frame(MagicMock(), PipelineContext(), pl.DataFrame())

    warnings = [
        record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING
    ]
    assert any("Source returned no rows." in msg for msg in warnings)
    assert any("Overwrite will truncate" in msg for msg in warnings)


def test_missing_optional_move_characteristics_columns_are_not_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = _cheap_move_characteristics_frame()
    metadata = MoveCharacteristics.get_metadata()

    with caplog.at_level(logging.INFO):
        casted = CastDataTypeTransformation(MoveCharacteristics).transform(frame)
        filtered = FilterColumnsTransformation(MoveCharacteristics).transform(casted)
        metadata.validate_dataframe_for_load(filtered)

    assert "evaluation_after" not in filtered.columns
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)
    assert any(
        "missing optional columns" in record.getMessage()
        and "evaluation_after" in record.getMessage()
        for record in caplog.records
    )
