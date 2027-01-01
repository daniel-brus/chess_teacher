"""Enrichment scores only the position before each move."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import chess
import numpy as np
import polars as pl
import pytest

from chess_teacher.pipelines.baseline_dump.tables import DumpMove, DumpMoveCharacteristics
from chess_teacher.pipelines.fen_eval_cache.service import PositionEvalService
from chess_teacher.pipelines.fen_eval_cache.store import MemoryEvalStore
from chess_teacher.pipelines.neural_network.data.create_training_set import TrainingDatumBuilder
from chess_teacher.pipelines.neural_network.model.candidate_eval import build_candidate_payload
from chess_teacher.pipelines.preprocessing.move_characteristics import (
    candidate_evaluations,
    stockfish_evaluation,
)
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.pipelines.preprocessing.pipeline_steps import (
    EnrichExpensiveMoveCharacteristicsStep,
)
from chess_teacher.utils.chess_utils import Color
from chess_teacher.utils.exception_utils import TransformationError
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext

_board = chess.Board()
_board.push_uci("e2e4")
_AFTER_E4 = _board.fen()
_board.push_uci("e7e5")
_BEFORE_2 = _board.fen()
_board.push_uci("g1f3")
_AFTER_2 = _board.fen()


def _frame() -> pl.DataFrame:
    return pl.DataFrame({
        "move_id": ["m1", "m2"],
        "game_id": ["g1", "g1"],
        "account_id": ["a1", "a1"],
        "fen_before": [chess.STARTING_FEN, _BEFORE_2],
        "fen_after": [_AFTER_E4, _AFTER_2],
        "move_uci": ["e2e4", "g1f3"],
        "ply": [1, 3],
    })


_TABLES = [
    pytest.param((Move, MoveCharacteristics), id="user"),
    pytest.param((DumpMove, DumpMoveCharacteristics), id="dump"),
]


@pytest.fixture(params=_TABLES)
def step(request: pytest.FixtureRequest) -> EnrichExpensiveMoveCharacteristicsStep:
    moves_class, characteristics_class = request.param
    return EnrichExpensiveMoveCharacteristicsStep(
        moves_class=moves_class, characteristics_class=characteristics_class
    )


def _eval(step: EnrichExpensiveMoveCharacteristicsStep):
    return next(
        t
        for t in step.transformations
        if isinstance(t, stockfish_evaluation.StockfishEvaluationTransformation)
    )


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def score(fen: str) -> float:
        seen.append(fen)
        return 0.3 if fen == chess.STARTING_FEN else 0.5

    service = PositionEvalService(
        store=MemoryEvalStore(),
        compute_scalar=score,
        compute_candidates=lambda _fen, _nodes: {"e2e4": 0.3},
    )
    monkeypatch.setattr(stockfish_evaluation, "get_position_eval_service", lambda: service)
    monkeypatch.setattr(candidate_evaluations, "get_position_eval_service", lambda: service)
    return seen


def test_step_skips_after_positions(
    calls: list[str], step: EnrichExpensiveMoveCharacteristicsStep
) -> None:
    df = _frame()
    for transformation in step.transformations:
        df = transformation.transform(df)
    assert sorted(calls) == sorted([chess.STARTING_FEN, _BEFORE_2])
    assert df["evaluation_before"].to_list() == [0.3, 0.5]
    assert df["evaluation_after"].null_count() == 2
    assert df["evaluation_delta"].null_count() == 2
    assert df["candidate_evaluations"][0] is not None
    step.characteristics_class.get_metadata().validate_dataframe_for_load(df)


def test_before_only_rejects_invalid_fen(calls: list[str]) -> None:
    del calls
    df = _frame().with_columns(pl.lit("nope").alias("fen_before"))
    with pytest.raises(TransformationError):
        _eval(EnrichExpensiveMoveCharacteristicsStep()).transform(df)


def test_completion_uses_evaluation_before(step: EnrichExpensiveMoveCharacteristicsStep) -> None:
    db_client = MagicMock()
    db_client.table_exists.return_value = True
    db_client.exists.return_value = True
    db_client.engine.execute_parameterized_query.return_value = []
    step._load_records(db_client, PipelineContext(user_id="u", account_id="a1"))
    probe = db_client.exists.call_args[0][1]
    sql = db_client.engine.execute_parameterized_query.call_args[0][0]
    for text in (probe, sql):
        assert "evaluation_before IS NULL" in text
        assert "evaluation_after" not in text

    row: dict[str, Any] = {
        "move_id": "m",
        "game_id": "g",
        "account_id": "a",
        "candidate_evaluations": {},
    }
    assert step.characteristics_class(**row, evaluation_before=0.1).is_expensive_complete()
    assert not step.characteristics_class(**row).is_expensive_complete()


def test_index_matches_completion_check(step: EnrichExpensiveMoveCharacteristicsStep) -> None:
    chars = step.characteristics_class
    expected = chars.sql_expensive_incomplete("").strip("()")
    assert expected in [index.where for index in chars.get_metadata().indexes]


def test_training_inputs_ignore_after_and_delta() -> None:
    move = Move(
        move_id="m1",
        game_id="g1",
        account_id="a1",
        move_nr=1,
        ply=1,
        move_san="e4",
        move_uci="e2e4",
        fen_before=chess.STARTING_FEN,
        fen_after=_AFTER_E4,
    )
    evals = {m.uci(): 0.1 for m in chess.Board().legal_moves}
    evals["e2e4"] = 0.4

    def datum(**extra: float):
        chars = MoveCharacteristics(
            move_id="m1",
            game_id="g1",
            account_id="a1",
            evaluation_before=0.3,
            candidate_evaluations=build_candidate_payload(evals),
            **extra,
        )
        return TrainingDatumBuilder.from_db_rows(move, chars, color=Color.WHITE, game_id="g1")

    full = datum(evaluation_after=-2.0, evaluation_delta=-2.3)
    skipped = datum()
    np.testing.assert_array_equal(full.state_vector(), skipped.state_vector())
    full_target = full.candidate_style_target()
    skipped_target = skipped.candidate_style_target()
    assert full_target is not None and skipped_target is not None
    for left, right in zip(full_target, skipped_target, strict=True):
        np.testing.assert_array_equal(left, right)
