"""Dump baseline job wiring: download, dump classes, suite gate, arena anchor."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from chess_teacher.bots.dump_baseline_score import (
    arena_anchor_for_bucket,
    dump_subject_spec,
    parse_dump_subject,
)
from chess_teacher.pipelines.baseline_dump.pipeline import build_dump_ingestion_pipeline
from chess_teacher.pipelines.baseline_dump.pipeline_steps import download_month_dump
from chess_teacher.pipelines.baseline_dump.tables import (
    DumpAccount,
    DumpGame,
    DumpMove,
    DumpRawGame,
)
from chess_teacher.pipelines.baseline_dump.training import (
    DUMP_BATCH_SIZE,
    DUMP_EPOCHS,
    DUMP_MAX_MOVES_PER_BATCH,
    DumpBaselineTraining,
)
from chess_teacher.pipelines.ingestion.pipeline_steps import LoadIngestedFilesToDB
from chess_teacher.pipelines.neural_network.training.pipeline_steps import (
    MAX_MOVES_PER_BASELINE_BATCH,
)
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.pipeline_steps import RawGamesToGamesStep
from chess_teacher.utils.chess_utils.rating_bands import bucket_arena_rating
from chess_teacher.utils.pipeline_utils.transformations import JoinWithTableTransformation


def test_download_rejects_a_bad_month(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="YYYY-MM"):
        download_month_dump("2026/11", tmp_path)


def test_download_reuses_an_existing_month_file(tmp_path: Path) -> None:
    target = tmp_path / "lichess_db_standard_rated_2026-11.pgn.zst"
    target.write_bytes(b"dump")
    assert download_month_dump("2026-11", tmp_path) == target


def test_dump_ingestion_pipeline_downloads_then_writes_raw_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.pipeline_base.get_db_client",
        lambda: MagicMock(),
    )
    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.transformations.get_db_client",
        lambda: MagicMock(),
    )
    pipeline = build_dump_ingestion_pipeline(
        month="2026-11",
        download_dir=tmp_path,
        speed="blitz",
        bucket="1300_1600",
    )
    assert [step.name for step in pipeline.steps] == [
        "DownloadLichessDump",
        "WriteDumpIngestFiles",
        "LoadIngestedFilesToDB",
    ]
    load = pipeline.steps[2]
    assert isinstance(load, LoadIngestedFilesToDB)
    assert load.table_metadata.schema_name == "baseline_dump"
    assert load.table_metadata.table_name == "raw_games"


def test_dump_preprocess_step_reads_the_dump_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "chess_teacher.utils.pipeline_utils.transformations.get_db_client",
        lambda: MagicMock(),
    )
    step = RawGamesToGamesStep(
        raw_games_class=DumpRawGame,
        games_class=DumpGame,
        accounts_class=DumpAccount,
    )
    join = next(
        item for item in step.transformations if isinstance(item, JoinWithTableTransformation)
    )
    assert step.source_table_metadata.schema_name == "baseline_dump"
    assert step.table_metadata.schema_name == "baseline_dump"
    assert join.with_table_metadata.schema_name == "baseline_dump"
    assert Game.get_metadata().schema_name == "games"


def test_dump_training_uses_larger_batches_and_more_epochs() -> None:
    scheme = DumpBaselineTraining(
        speed="blitz",
        bucket="1300_1600",
        account_id="acct",
        artifact_dir=Path("storage/rating-baselines/blitz/1300_1600"),
    )
    assert scheme.epochs == DUMP_EPOCHS
    assert scheme.batch_size == DUMP_BATCH_SIZE
    assert DUMP_MAX_MOVES_PER_BATCH > MAX_MOVES_PER_BASELINE_BATCH
    assert scheme.min_new_moves == 1
    assert DumpMove.get_metadata().schema_name == "baseline_dump"


def test_arena_anchor_stays_inside_stockfish_uci_elo() -> None:
    assert bucket_arena_rating("1300_1600") == 1450
    assert arena_anchor_for_bucket("under_700") == 1320
    assert arena_anchor_for_bucket("1300_1600") == 1450
    assert arena_anchor_for_bucket("over_2200") == 2350


def test_dump_subject_round_trip() -> None:
    spec = dump_subject_spec("rapid", "1600_1900")
    assert spec == "dump:rapid:1600_1900"
    assert parse_dump_subject(spec) == ("rapid", "1600_1900")
