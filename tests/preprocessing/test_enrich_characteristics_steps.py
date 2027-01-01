"""Tests for MoveCharacteristics expensive-column completeness helpers and enrich steps."""

from __future__ import annotations

from unittest.mock import MagicMock

import polars as pl
import pytest

from chess_teacher.pipelines.modes import PipelineMode
from chess_teacher.pipelines.preprocessing.moves import MoveCharacteristics
from chess_teacher.pipelines.preprocessing.pipeline_steps import (
    CHEAP_ENRICH_GAME_IDS_EXTRA,
    EnrichCheapMoveCharacteristicsStep,
    EnrichExpensiveMoveCharacteristicsStep,
    ExtractUserMovesStep,
)
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext


def test_sql_expensive_complete_and_incomplete() -> None:
    complete = MoveCharacteristics.sql_expensive_complete("mc")
    incomplete = MoveCharacteristics.sql_expensive_incomplete("mc")
    assert "mc.evaluation_before IS NOT NULL" in complete
    assert "mc.candidate_evaluations IS NOT NULL" in complete
    assert " AND " in complete
    assert "mc.evaluation_before IS NULL" in incomplete
    assert "mc.candidate_evaluations IS NULL" in incomplete
    assert incomplete.startswith("(") and incomplete.endswith(")")


def test_is_expensive_complete() -> None:
    incomplete = MoveCharacteristics(move_id="m1", game_id="g1", account_id="a1")
    assert incomplete.is_expensive_complete() is False
    partial = MoveCharacteristics(
        move_id="m1",
        game_id="g1",
        account_id="a1",
        evaluation_before=0.5,
    )
    assert partial.is_expensive_complete() is False
    complete = MoveCharacteristics(
        move_id="m1",
        game_id="g1",
        account_id="a1",
        evaluation_before=0.5,
        candidate_evaluations={"version": 1, "evals": {}},
    )
    assert complete.is_expensive_complete() is True


def test_cheap_step_excludes_stockfish_transforms() -> None:
    step = EnrichCheapMoveCharacteristicsStep()
    names = [type(t).__name__ for t in step.transformations]
    assert "StockfishEvaluationTransformation" not in names
    assert "CandidateEvaluationsTransformation" not in names
    assert "MaterialBalanceTransformation" in names
    assert "MoveFlagsTransformation" in names
    assert step.batch_size == 2000


def test_expensive_step_only_stockfish_transforms() -> None:
    step = EnrichExpensiveMoveCharacteristicsStep()
    names = [type(t).__name__ for t in step.transformations]
    assert names.count("StockfishEvaluationTransformation") == 1
    assert names.count("CandidateEvaluationsTransformation") == 1
    assert "MaterialBalanceTransformation" not in names
    assert step.on is None
    assert step.batch_size == 2000
    assert step.source_column == "move_id"


def test_expensive_load_filters_incomplete_in_incremental() -> None:
    step = EnrichExpensiveMoveCharacteristicsStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.exists.return_value = True
    captured_sql: list[str] = []

    def capture_query(sql: str, _params: dict) -> list[dict]:
        captured_sql.append(sql)
        return [
            {
                "move_id": "m1",
                "game_id": "g1",
                "account_id": "acct-1",
                "fen_before": "fen-a",
                "fen_after": "fen-b",
                "move_uci": "e2e4",
                "ply": 4,
            }
        ]

    db_client.engine.execute_parameterized_query.side_effect = capture_query
    context = PipelineContext(user_id="u1", account_id="acct-1")
    df = step._load_records(db_client, context)
    assert df.height == 1
    assert db_client.exists.called
    assert len(captured_sql) == 1
    assert "FROM" in captured_sql[0] and "move_characteristics" in captured_sql[0]
    assert "evaluation_before IS NULL" in captured_sql[0]
    assert "candidate_evaluations IS NULL" in captured_sql[0]
    assert "acct-1" in captured_sql[0]
    assert 'ORDER BY mc."move_id"' in captured_sql[0]
    assert "LIMIT 2000" in captured_sql[0]


def test_expensive_load_fast_path_skips_when_complete() -> None:
    step = EnrichExpensiveMoveCharacteristicsStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.exists.return_value = False
    context = PipelineContext(user_id="u1", account_id="acct-1")
    df = step._load_records(db_client, context)
    assert df.height == 0
    db_client.exists.assert_called_once()
    db_client.engine.execute_parameterized_query.assert_not_called()


def test_expensive_load_keyset_pagination() -> None:
    step = EnrichExpensiveMoveCharacteristicsStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    captured_sql: list[str] = []

    def capture_query(sql: str, _params: dict) -> list[dict]:
        captured_sql.append(sql)
        return []

    db_client.engine.execute_parameterized_query.side_effect = capture_query
    context = PipelineContext(user_id="u1", account_id="acct-1")
    step._load_records(db_client, context, after_key="move-100")
    db_client.exists.assert_not_called()
    assert 'mc."move_id" >' in captured_sql[0]
    assert "move-100" in captured_sql[0]
    assert "LIMIT 2000" in captured_sql[0]


def test_expensive_load_skips_incomplete_filter_on_reprocess() -> None:
    step = EnrichExpensiveMoveCharacteristicsStep(mode=PipelineMode.REPROCESS)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    captured_sql: list[str] = []

    def capture_query(sql: str, _params: dict) -> list[dict]:
        captured_sql.append(sql)
        return []

    db_client.engine.execute_parameterized_query.side_effect = capture_query
    context = PipelineContext(user_id="u1", account_id="acct-1")
    df = step._load_records(db_client, context)
    assert df.height == 0
    db_client.exists.assert_not_called()
    assert "evaluation_before IS NULL" not in captured_sql[0]
    assert "acct-1" in captured_sql[0]


def test_cheap_load_fast_path_skips_when_counts_match() -> None:
    step = EnrichCheapMoveCharacteristicsStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.get_row_count.return_value = 100
    context = PipelineContext(user_id="u1", account_id="acct-1")
    df = step._load_records(db_client, context)
    assert df.height == 0
    assert db_client.get_row_count.call_count == 2
    db_client.read.assert_not_called()


def test_cheap_load_runs_anti_join_when_moves_ahead() -> None:
    step = EnrichCheapMoveCharacteristicsStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.get_row_count.side_effect = [5, 3]
    db_client.engine.execute_parameterized_query.return_value = []
    context = PipelineContext(user_id="u1", account_id="acct-1")
    step._load_records(db_client, context)
    db_client.read.assert_not_called()
    sql = db_client.engine.execute_parameterized_query.call_args[0][0]
    assert "NOT EXISTS" in sql
    assert '_inc_tgt."move_id" = _inc_src."move_id"' in sql
    assert "LEFT JOIN" not in sql


def test_cheap_load_scopes_to_extract_game_ids() -> None:
    step = EnrichCheapMoveCharacteristicsStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.get_row_count.side_effect = [5, 3]
    db_client.engine.execute_parameterized_query.return_value = []
    context = PipelineContext(user_id="u1", account_id="acct-1")
    context.extras[CHEAP_ENRICH_GAME_IDS_EXTRA] = {"game-a", "game-b"}
    step._load_records(db_client, context)
    sql = db_client.engine.execute_parameterized_query.call_args[0][0]
    assert 'm."game_id" IN (' in sql
    assert "'game-a'" in sql
    assert "'game-b'" in sql
    assert "NOT EXISTS" in sql
    assert 'c."move_id" = m."move_id"' in sql


def test_extract_user_moves_records_game_ids_for_cheap_enrich(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = ExtractUserMovesStep(mode=PipelineMode.INCREMENTAL)
    db_client = MagicMock()
    context = PipelineContext(user_id="u1", account_id="acct-1")
    source_df = pl.DataFrame({
        "game_id": ["g1", "g1", "g2"],
        "account_id": ["acct-1", "acct-1", "acct-1"],
        "cleaned_pgn": ["x", "x", "y"],
        "color": ["white", "white", "black"],
        "variant": ["standard", "standard", "standard"],
    })
    monkeypatch.setattr(
        step,
        "_save_records",
        lambda *_args, **_kwargs: MagicMock(rows_inserted=0, rows_updated=0, rows_deleted=0),
    )
    # Skip heavy transforms; still exercise game_id stash before parent processing.
    step.transformations = []
    step._process_loaded_frame(db_client, context, source_df)
    assert context.extras[CHEAP_ENRICH_GAME_IDS_EXTRA] == {"g1", "g2"}


def test_expensive_step_save_path_uses_upsert() -> None:
    """Smoke: empty load short-circuits without error."""
    step = EnrichExpensiveMoveCharacteristicsStep()
    db_client = MagicMock()
    db_client.ensure_metadata.return_value = None
    db_client.table_exists.return_value = True
    db_client.exists.return_value = False

    context = PipelineContext(user_id="u1", account_id="acct-1")
    step.run(db_client, context)
    db_client.merge.assert_not_called()


def test_cheap_load_retry_scans_whole_account() -> None:
    step = EnrichCheapMoveCharacteristicsStep(mode=PipelineMode.RETRY)
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.get_row_count.return_value = 5
    db_client.engine.execute_parameterized_query.return_value = []
    context = PipelineContext(user_id="u1", account_id="acct-1")
    context.extras[CHEAP_ENRICH_GAME_IDS_EXTRA] = {"game-a"}
    step._load_records(db_client, context)
    sql = db_client.engine.execute_parameterized_query.call_args[0][0]
    assert '_inc_tgt."move_id" = _inc_src."move_id"' in sql
    assert "game-a" not in sql
    assert "acct-1" in sql
