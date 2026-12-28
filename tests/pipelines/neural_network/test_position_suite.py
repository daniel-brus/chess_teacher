"""Unit tests for the rating-band position suite (no Stockfish / TF / network)."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from chess_teacher.pipelines.neural_network.position_suite import (
    BUCKET_OVER_2200,
    BUCKET_UNDER_700,
    KIND_BEST,
    KIND_BLUNDER,
    PROVISIONAL_BOUNDS_ARE_PROVISIONAL,
    PROVISIONAL_BOUNDS_NOTE,
    PROVISIONAL_BUCKET_BOUNDS,
    RATING_BUCKET_IDS,
    SUITE_TARGET_SIZE,
    PositionSuiteError,
    SuiteBounds,
    SuitePosition,
    bounds_for_bucket,
    default_fixture_path,
    evaluate_suite,
    load_suite,
    parse_suite_payload,
    score_position,
)

# Fool's mate: Black to move, Qh4#.
_FOOLS_MATE_FEN = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"
# After 1.f3 e5, White to move; g4 allows Qh4#.
_FOOLS_BLUNDER_FEN = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2"
# Scandinavian: Black queen on d5 attacked by Nc3; ...e6 leaves the queen hanging.
_HANGING_QUEEN_FEN = "rnb1kbnr/ppp1pppp/8/3q4/8/2N5/PPPP1PPP/R1BQKBNR b KQkq - 1 3"


def _best_position() -> SuitePosition:
    return SuitePosition(
        id="best_fools_mate",
        fen=_FOOLS_MATE_FEN,
        kind=KIND_BEST,
        accepted_ucis=("d8h4",),
    )


def _blunder_position() -> SuitePosition:
    return SuitePosition(
        id="blunder_g4_allows_mate",
        fen=_FOOLS_BLUNDER_FEN,
        kind=KIND_BLUNDER,
        forbidden_ucis=("g2g4",),
    )


def _write_fixture(path: Path, positions: list[dict]) -> Path:
    path.write_text(
        json.dumps({"version": 1, "positions": positions}),
        encoding="utf-8",
    )
    return path


def test_provisional_bounds_cover_every_bucket_and_are_marked() -> None:
    assert PROVISIONAL_BOUNDS_ARE_PROVISIONAL is True
    assert "PROVISIONAL" in PROVISIONAL_BOUNDS_NOTE
    assert set(PROVISIONAL_BUCKET_BOUNDS) == set(RATING_BUCKET_IDS)
    previous_blunder = 1.0
    previous_best = 0.0
    for bucket_id in RATING_BUCKET_IDS:
        bounds = bounds_for_bucket(bucket_id)
        assert 0.0 <= bounds.max_blunder_rate <= 1.0
        assert 0.0 <= bounds.min_best_move_rate <= 1.0
        # Lower buckets may miss more: blunder allowance falls and best-move
        # requirement rises as the bucket rating rises.
        assert bounds.max_blunder_rate <= previous_blunder
        assert bounds.min_best_move_rate >= previous_best
        previous_blunder = bounds.max_blunder_rate
        previous_best = bounds.min_best_move_rate


def test_unknown_bucket_raises() -> None:
    with pytest.raises(PositionSuiteError, match="Unknown rating bucket"):
        bounds_for_bucket("bullet_9999")


def test_score_blunder_fails_only_on_forbidden_move() -> None:
    position = _blunder_position()
    failed = score_position(position, "g2g4")
    assert failed.passed is False
    assert failed.reason == "played_forbidden_blunder"
    avoided = score_position(position, "e2e4")
    assert avoided.passed is True
    illegal = score_position(position, "e2e5")
    assert illegal.passed is False
    assert illegal.reason == "illegal_or_missing_move"


def test_score_best_succeeds_only_on_accepted_move() -> None:
    position = _best_position()
    hit = score_position(position, "d8h4")
    assert hit.passed is True
    miss = score_position(position, "g8f6")
    assert miss.passed is False
    assert miss.reason == "missed_accepted_best"


def test_evaluate_suite_counts_and_bucket_pass_fail() -> None:
    positions = (_blunder_position(), _best_position())

    def perfect(board: chess.Board) -> str:
        if board.fen() == chess.Board(_FOOLS_MATE_FEN).fen():
            return "d8h4"
        return "e2e4"

    high = evaluate_suite(perfect, BUCKET_OVER_2200, positions=positions)
    assert high.n_positions == 2
    assert high.n_blunder == 1
    assert high.n_best == 1
    assert high.n_blunder_failed == 0
    assert high.n_best_hit == 1
    assert high.blunder_rate == 0.0
    assert high.best_move_rate == 1.0
    assert high.passed is True
    assert high.bounds_provisional is True

    def weak(board: chess.Board) -> str:
        if board.fen() == chess.Board(_FOOLS_MATE_FEN).fen():
            return "g8f6"
        return "g2g4"

    low = evaluate_suite(weak, BUCKET_UNDER_700, positions=positions)
    assert low.n_blunder_failed == 1
    assert low.n_best_hit == 0
    assert low.blunder_rate == 1.0
    assert low.best_move_rate == 0.0
    assert low.passed is False


def test_same_rates_can_pass_low_bucket_and_fail_high_bucket() -> None:
    # 1/2 blunders missed = 0.50; 1/2 best moves hit = 0.50.
    # under_700 provisional: max blunder 0.50, min best 0.30 -> pass
    # over_2200 provisional: max blunder 0.06, min best 0.88 -> fail
    positions = (
        _blunder_position(),
        SuitePosition(
            id="blunder_hanging_queen",
            fen=_HANGING_QUEEN_FEN,
            kind=KIND_BLUNDER,
            forbidden_ucis=("e7e6",),
        ),
        _best_position(),
        SuitePosition(
            id="best_take_hanging_queen",
            fen="r1bqkbnr/pppp1ppp/2n5/4Q3/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 0 3",
            kind=KIND_BEST,
            accepted_ucis=("c6e5",),
        ),
    )

    def mixed(board: chess.Board) -> str:
        fen = board.fen()
        if fen == chess.Board(_FOOLS_BLUNDER_FEN).fen():
            return "g2g4"
        if fen == chess.Board(_HANGING_QUEEN_FEN).fen():
            return "d5a5"
        if fen == chess.Board(_FOOLS_MATE_FEN).fen():
            return "d8h4"
        return "g8f6"

    low = evaluate_suite(mixed, BUCKET_UNDER_700, positions=positions)
    high = evaluate_suite(mixed, BUCKET_OVER_2200, positions=positions)
    assert low.blunder_rate == 0.5
    assert low.best_move_rate == 0.5
    assert low.passed is True
    assert high.passed is False


def test_evaluate_suite_uses_chooser_callback_and_does_not_mutate_caller_board() -> None:
    seen: list[str] = []

    def chooser(board: chess.Board) -> str:
        seen.append(board.fen())
        board.push_san("e4")
        return "e2e4"

    result = evaluate_suite(chooser, BUCKET_UNDER_700, positions=(_blunder_position(),))
    assert seen == [chess.Board(_FOOLS_BLUNDER_FEN).fen()]
    assert result.n_blunder_failed == 0


def test_load_default_starter_fixture() -> None:
    path = default_fixture_path()
    assert path.is_file()
    positions = load_suite()
    assert len(positions) == SUITE_TARGET_SIZE
    assert len({position.id for position in positions}) == len(positions)
    kinds = {position.kind for position in positions}
    assert kinds == {KIND_BLUNDER, KIND_BEST}
    for position in positions:
        board = chess.Board(position.fen)
        assert board.is_valid()
        assert not board.is_game_over()
        legal = {move.uci() for move in board.legal_moves}
        if position.kind == KIND_BLUNDER:
            assert position.forbidden_ucis
            assert set(position.forbidden_ucis) <= legal
            assert set(position.forbidden_ucis) != legal
        else:
            assert position.accepted_ucis
            assert set(position.accepted_ucis) <= legal


def test_fails_to_save_blunders_do_not_forbid_saving_moves() -> None:
    for position in load_suite():
        if "fails_to_save" not in position.id:
            continue
        board = chess.Board(position.fen)
        color = board.turn
        hanging = [
            square
            for square, piece in board.piece_map().items()
            if piece.color == color
            and board.is_attacked_by(not color, square)
            and not board.is_attacked_by(color, square)
        ]
        assert hanging
        for uci in position.forbidden_ucis:
            board.push_uci(uci)
            still_hanging = False
            for square in hanging:
                piece = board.piece_at(square)
                if (
                    piece is not None
                    and piece.color == color
                    and board.is_attacked_by(board.turn, square)
                    and not board.is_attacked_by(color, square)
                ):
                    still_hanging = True
            board.pop()
            assert still_hanging, f"{position.id} forbids saving move {uci}"


def test_loader_holds_about_one_hundred_positions(tmp_path: Path) -> None:
    records = []
    for index in range(SUITE_TARGET_SIZE):
        if index % 2 == 0:
            records.append({
                "id": f"blunder_{index:03d}",
                "fen": _FOOLS_BLUNDER_FEN,
                "kind": "blunder",
                "forbidden_ucis": ["g2g4"],
            })
        else:
            records.append({
                "id": f"best_{index:03d}",
                "fen": _FOOLS_MATE_FEN,
                "kind": "best",
                "accepted_ucis": ["d8h4"],
            })
    # Unique FENs: vary halfmove clock so the loader's duplicate-FEN check
    # still accepts a 100-position file built from two base positions.
    for index, record in enumerate(records):
        board = chess.Board(record["fen"])
        board.halfmove_clock = index
        record["fen"] = board.fen()
    fixture = _write_fixture(tmp_path / "suite_100.json", records)
    loaded = load_suite(fixture)
    assert len(loaded) == SUITE_TARGET_SIZE

    def chooser(board: chess.Board) -> str:
        if board.turn == chess.BLACK:
            return "d8h4"
        return "e2e4"

    result = evaluate_suite(
        chooser,
        BUCKET_UNDER_700,
        fixture_path=fixture,
    )
    assert result.n_positions == SUITE_TARGET_SIZE
    assert result.n_blunder == 50
    assert result.n_best == 50
    assert result.passed is True


def test_parse_rejects_illegal_uci_and_unknown_kind() -> None:
    with pytest.raises(PositionSuiteError, match="illegal UCIs"):
        parse_suite_payload({
            "positions": [
                {
                    "id": "bad_uci",
                    "fen": _FOOLS_MATE_FEN,
                    "kind": "best",
                    "accepted_ucis": ["a1a1"],
                }
            ]
        })
    with pytest.raises(PositionSuiteError, match="kind"):
        parse_suite_payload({
            "positions": [
                {
                    "id": "bad_kind",
                    "fen": _FOOLS_MATE_FEN,
                    "kind": "tactic",
                    "accepted_ucis": ["d8h4"],
                }
            ]
        })


def test_custom_bounds_override_provisional_table() -> None:
    custom = {
        BUCKET_UNDER_700: SuiteBounds(max_blunder_rate=0.0, min_best_move_rate=1.0),
    }

    def perfect(board: chess.Board) -> chess.Move:
        return chess.Move.from_uci("d8h4")

    result = evaluate_suite(
        perfect,
        BUCKET_UNDER_700,
        positions=(_best_position(),),
        bounds=custom,
    )
    assert result.passed is True
    assert result.bounds_provisional is False
    assert result.max_blunder_rate == 0.0
    assert result.min_best_move_rate == 1.0
