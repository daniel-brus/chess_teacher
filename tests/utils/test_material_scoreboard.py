"""Captured pieces and material advantage for the play scoreboard."""

from __future__ import annotations

import chess

from chess_teacher.utils.chess_utils.material_scoreboard import (
    captured_piece_types,
    format_advantage,
    format_captured_symbols,
    material_advantage_pawns,
    side_scoreboard,
)


def test_start_position_has_no_captures_or_advantage() -> None:
    board = chess.Board()
    captured = captured_piece_types(board)
    assert captured[chess.WHITE] == ()
    assert captured[chess.BLACK] == ()
    assert material_advantage_pawns(board, chess.WHITE) == 0
    assert material_advantage_pawns(board, chess.BLACK) == 0


def test_capture_sequence_tracks_pieces_and_advantage() -> None:
    board = chess.Board()
    # 1. e4 e5 2. Qh5 Nc6 3. Qxe5+
    for uci in ("e2e4", "e7e5", "d1h5", "b8c6", "h5e5"):
        board.push_uci(uci)

    captured = captured_piece_types(board)
    assert captured[chess.WHITE] == (chess.PAWN,)
    assert captured[chess.BLACK] == ()
    assert material_advantage_pawns(board, chess.WHITE) == 1
    assert material_advantage_pawns(board, chess.BLACK) == 0

    white = side_scoreboard(board, chess.WHITE)
    assert white.captured == (chess.PAWN,)
    assert white.advantage == 1
    assert format_captured_symbols(white.captured, captured_color=chess.BLACK) == "♟"
    assert format_advantage(white.advantage) == "+1"


def test_en_passant_counts_as_pawn_capture() -> None:
    board = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5", "e5d6"):
        board.push_uci(uci)
    assert captured_piece_types(board)[chess.WHITE] == (chess.PAWN,)


def test_multiple_captures_sort_queen_before_pawn() -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "d1h5", "d7d6", "h5e5", "d8e7", "e5e7"):
        board.push_uci(uci)
    assert captured_piece_types(board)[chess.WHITE] == (chess.QUEEN, chess.PAWN)
