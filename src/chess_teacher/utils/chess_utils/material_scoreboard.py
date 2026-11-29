"""Captured pieces and material advantage for play / UI scoreboards."""

from __future__ import annotations

from dataclasses import dataclass

import chess

from chess_teacher.utils.chess_utils.fen_metrics import material_balance_white_pov

_CAPTURE_ORDER: tuple[chess.PieceType, ...] = (
    chess.QUEEN,
    chess.ROOK,
    chess.BISHOP,
    chess.KNIGHT,
    chess.PAWN,
)

_UNICODE: dict[tuple[bool, chess.PieceType], str] = {
    (chess.WHITE, chess.PAWN): "♙",
    (chess.WHITE, chess.KNIGHT): "♘",
    (chess.WHITE, chess.BISHOP): "♗",
    (chess.WHITE, chess.ROOK): "♖",
    (chess.WHITE, chess.QUEEN): "♕",
    (chess.BLACK, chess.PAWN): "♟",
    (chess.BLACK, chess.KNIGHT): "♞",
    (chess.BLACK, chess.BISHOP): "♝",
    (chess.BLACK, chess.ROOK): "♜",
    (chess.BLACK, chess.QUEEN): "♛",
}


@dataclass(frozen=True)
class SideScoreboard:
    """Pieces this side captured, plus pawn advantage when this side is ahead."""

    captured: tuple[chess.PieceType, ...]
    advantage: int


def captured_piece_types(board: chess.Board) -> dict[chess.Color, tuple[chess.PieceType, ...]]:
    """Return piece types each side captured, ordered queen→pawn."""
    white: list[chess.PieceType] = []
    black: list[chess.PieceType] = []
    replay = chess.Board()
    for move in board.move_stack:
        if replay.is_capture(move):
            if replay.is_en_passant(move):
                captured_type = chess.PAWN
            else:
                victim = replay.piece_at(move.to_square)
                if victim is None:
                    raise RuntimeError(f"Capture without victim on {move.uci()}")
                captured_type = victim.piece_type
            if replay.turn == chess.WHITE:
                white.append(captured_type)
            else:
                black.append(captured_type)
        replay.push(move)

    def _ordered(pieces: list[chess.PieceType]) -> tuple[chess.PieceType, ...]:
        return tuple(sorted(pieces, key=lambda p: _CAPTURE_ORDER.index(p)))

    return {chess.WHITE: _ordered(white), chess.BLACK: _ordered(black)}


def material_advantage_pawns(board: chess.Board, color: chess.Color) -> int:
    """Non-negative pawn advantage for ``color`` (0 if equal or behind)."""
    white_pov = int(material_balance_white_pov(board.fen(en_passant="fen")))
    advantage = white_pov if color == chess.WHITE else -white_pov
    return max(0, advantage)


def side_scoreboard(board: chess.Board, color: chess.Color) -> SideScoreboard:
    """Scoreboard strip for one side: captured pieces + advantage when ahead."""
    return SideScoreboard(
        captured=captured_piece_types(board)[color],
        advantage=material_advantage_pawns(board, color),
    )


def format_captured_symbols(
    captured: tuple[chess.PieceType, ...],
    *,
    captured_color: chess.Color,
) -> str:
    """Unicode glyphs for captured pieces (shown in the captured piece's color)."""
    return "".join(_UNICODE[(captured_color, piece)] for piece in captured)


def format_advantage(advantage: int) -> str:
    """Chess.com-style ``+N`` when ahead; empty when not."""
    if advantage <= 0:
        return ""
    return f"+{advantage}"
