"""When a chess game is over, including draws a bot will never claim.

python-chess ends a game on checkmate, stalemate, insufficient material,
fivefold repetition, and the 75-move rule. Threefold repetition and the
50-move rule are only draws if a player claims them. Neither bot claims, so a
match that ignores those two rules shuffles until the automatic cutoff.

Push moves with ``Board.push``. Replacing the board via ``set_fen`` drops the
move stack, so repetition is never seen and the halfmove clock restarts.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import chess


class StopReason(StrEnum):
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    THREEFOLD_REPETITION = "threefold_repetition"
    FIVEFOLD_REPETITION = "fivefold_repetition"
    FIFTY_MOVES = "fifty_move_rule"
    SEVENTYFIVE_MOVES = "seventyfive_move_rule"
    PLY_CAP = "ply_cap"
    ILLEGAL_MOVE = "illegal_move"


# 50 full moves is 100 plies. A cap at or below that fires before the 50-move
# rule can, so the arena default sits above it. Pawn moves and captures reset
# the counter, which keeps a game finite but long; the cap bounds that.
DEFAULT_MAX_PLIES = 200

_TERMINATION_REASONS: dict[chess.Termination, StopReason] = {
    chess.Termination.CHECKMATE: StopReason.CHECKMATE,
    chess.Termination.STALEMATE: StopReason.STALEMATE,
    chess.Termination.INSUFFICIENT_MATERIAL: StopReason.INSUFFICIENT_MATERIAL,
    chess.Termination.SEVENTYFIVE_MOVES: StopReason.SEVENTYFIVE_MOVES,
    chess.Termination.FIVEFOLD_REPETITION: StopReason.FIVEFOLD_REPETITION,
    chess.Termination.FIFTY_MOVES: StopReason.FIFTY_MOVES,
    chess.Termination.THREEFOLD_REPETITION: StopReason.THREEFOLD_REPETITION,
}


@dataclass(frozen=True)
class GameStop:
    result: str
    reason: StopReason
    winner: chess.Color | None
    adjudicated: bool = False


def board_is_over(board: chess.Board) -> bool:
    """True when the position is a finished game, including claimable draws."""
    return board.outcome(claim_draw=True) is not None


def result_from_winner(winner: chess.Color | None) -> str:
    if winner is None:
        return "1/2-1/2"
    return "1-0" if winner == chess.WHITE else "0-1"


def stop_reason(board: chess.Board, *, max_plies: int | None = None) -> GameStop | None:
    """Return why play should stop, or ``None`` while the game continues.

    A legal finish wins over the ply cap, so mate on the final ply is mate.
    """
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        reason = _TERMINATION_REASONS.get(outcome.termination, StopReason.ILLEGAL_MOVE)
        return GameStop(
            result=result_from_winner(outcome.winner),
            reason=reason,
            winner=outcome.winner,
        )
    if not any(board.legal_moves):
        return GameStop(
            result="1/2-1/2",
            reason=StopReason.STALEMATE,
            winner=None,
        )
    if max_plies is not None and board.ply() >= max_plies:
        return GameStop(
            result="1/2-1/2",
            reason=StopReason.PLY_CAP,
            winner=None,
            adjudicated=True,
        )
    return None


def forfeit_stop(board: chess.Board) -> GameStop:
    """The side to move played an illegal move and loses."""
    winner = not board.turn
    return GameStop(
        result=result_from_winner(winner),
        reason=StopReason.ILLEGAL_MOVE,
        winner=winner,
        adjudicated=True,
    )
