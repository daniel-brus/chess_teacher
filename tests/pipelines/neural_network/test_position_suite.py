"""Position suite scoring and provisional rating bounds."""

from __future__ import annotations

import chess

from chess_teacher.pipelines.neural_network.position_suite import (
    SuitePosition,
    evaluate_suite,
    load_suite,
)
from chess_teacher.pipelines.neural_network.rating_bands import RatingBucket


def test_starter_suite_loads_and_positions_are_legal() -> None:
    positions = load_suite()
    assert len(positions) >= 20
    assert {position.kind for position in positions} == {"blunder", "best"}
    for position in positions:
        board = chess.Board(position.fen)
        assert board.is_valid()
        for uci in (*position.forbidden_uci, *position.accepted_uci):
            assert chess.Move.from_uci(uci) in board.legal_moves


def test_suite_passes_when_chooser_avoids_blunders_and_finds_mates() -> None:
    positions = [
        SuitePosition("b", chess.STARTING_FEN, "blunder", forbidden_uci=("f2f3",)),
        SuitePosition("m", "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "best", accepted_uci=("e1e8",)),
    ]

    def chooser(board: chess.Board) -> str:
        if board.piece_at(chess.E1) and board.piece_at(chess.E1).piece_type == chess.ROOK:
            return "e1e8"
        return "e2e4"

    result = evaluate_suite(chooser, bucket=RatingBucket.RATING_1300_1600, positions=positions)
    assert result["passed"] is True
    assert result["bounds_provisional"] is True
    assert result["blunder_hits"] == 0
    assert result["best_hits"] == 1


def test_suite_fails_when_chooser_blunders() -> None:
    positions = [
        SuitePosition("b", chess.STARTING_FEN, "blunder", forbidden_uci=("f2f3",)),
    ]
    result = evaluate_suite(
        lambda board: "f2f3",
        bucket=RatingBucket.OVER_2200,
        positions=positions,
    )
    assert result["passed"] is False
    assert result["blunder_rate"] == 1.0
