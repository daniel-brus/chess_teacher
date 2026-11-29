from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import chess

from chess_teacher.bots import ChessBot, get_bot_preset
from chess_teacher.bots.move_analysis import BotMoveAnalysis
from chess_teacher.bots.presets import (
    BASELINE_PRESET_PREFIX,
    BASELINE_TEMPERATURE_DEFAULT,
    PERSONAL_PRESET_PREFIX,
)
from chess_teacher.utils.chess_utils.game_end import board_is_over
from chess_teacher.utils.db.client import DatabaseClient


@dataclass
class PlayGameState:
    board: chess.Board
    user_color: chess.Color
    preset_key: str
    last_move_uci: str | None
    instance_id: int
    pending_bot_move: bool
    resigned: bool = False
    baseline_temperature: float = BASELINE_TEMPERATURE_DEFAULT


def resolve_user_color(choice: str) -> chess.Color:
    normalized = choice.strip().lower()
    if normalized == "white":
        return chess.WHITE
    if normalized == "black":
        return chess.BLACK
    if normalized == "random":
        return random.choice([chess.WHITE, chess.BLACK])
    raise ValueError(f"Unsupported color choice: {choice!r}")


def user_color_label(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def orientation_for_user(user_color: chess.Color) -> str:
    return "white" if user_color == chess.WHITE else "black"


def state_fen(state: PlayGameState) -> str:
    return state.board.fen(en_passant="fen")


def is_user_turn(state: PlayGameState) -> bool:
    return (
        not state.resigned
        and state.board.turn == state.user_color
        and not board_is_over(state.board)
    )


def is_bot_thinking(state: PlayGameState) -> bool:
    return state.pending_bot_move and not board_is_over(state.board) and not state.resigned


def is_game_finished(state: PlayGameState) -> bool:
    return state.resigned or board_is_over(state.board)


def user_won(state: PlayGameState) -> bool:
    if state.resigned or not board_is_over(state.board):
        return False
    outcome = state.board.outcome(claim_draw=True)
    return outcome is not None and outcome.winner == state.user_color


def create_bot(
    preset_key: str,
    *,
    baseline_temperature: float | None = None,
    db_client: DatabaseClient | None = None,
    user_id: str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ChessBot:
    progress = on_progress or (lambda _message: None)
    progress("Loading opponent settings…")
    preset = get_bot_preset(preset_key, db_client=db_client, user_id=user_id)
    neural = preset_key.startswith(BASELINE_PRESET_PREFIX) or preset_key.startswith(
        PERSONAL_PRESET_PREFIX
    )
    if neural:
        temperature = (
            BASELINE_TEMPERATURE_DEFAULT
            if baseline_temperature is None
            else float(baseline_temperature)
        )
        return preset.factory(temperature=temperature, on_progress=on_progress)
    progress("Starting Stockfish engine…")
    return preset.factory()


PLAY_BOT_SESSION_KEY = "play_game_bot"


def close_bot(bot: ChessBot | None) -> None:
    if bot is not None:
        bot.close()


def close_stored_play_bot(store: Any) -> None:
    """Close the play bot stored on a Streamlit session, if there is one."""
    bot = store.get(PLAY_BOT_SESSION_KEY)
    if isinstance(bot, ChessBot):
        close_bot(bot)


def game_needs_live_bot(state: PlayGameState) -> bool:
    """A finished game must not start a child just to draw the board."""
    return not is_game_finished(state)


def start_new_game(
    user_color_choice: str,
    preset_key: str,
    *,
    baseline_temperature: float = BASELINE_TEMPERATURE_DEFAULT,
) -> PlayGameState:
    user_color = resolve_user_color(user_color_choice)
    board = chess.Board()
    return PlayGameState(
        board=board,
        user_color=user_color,
        preset_key=preset_key,
        last_move_uci=None,
        instance_id=0,
        pending_bot_move=user_color == chess.BLACK,
        baseline_temperature=float(baseline_temperature),
    )


def resign_game(state: PlayGameState) -> PlayGameState:
    return PlayGameState(
        board=state.board.copy(),
        user_color=state.user_color,
        preset_key=state.preset_key,
        last_move_uci=state.last_move_uci,
        instance_id=state.instance_id,
        pending_bot_move=False,
        resigned=True,
        baseline_temperature=state.baseline_temperature,
    )


def apply_legal_move(state: PlayGameState, move: chess.Move) -> PlayGameState:
    if move not in state.board.legal_moves:
        raise ValueError(f"Illegal move: {move.uci()}")
    state.board.push(move)
    return PlayGameState(
        board=state.board,
        user_color=state.user_color,
        preset_key=state.preset_key,
        last_move_uci=move.uci(),
        instance_id=state.instance_id + 1,
        pending_bot_move=not board_is_over(state.board) and state.board.turn != state.user_color,
        resigned=state.resigned,
        baseline_temperature=state.baseline_temperature,
    )


def apply_uci_move(state: PlayGameState, uci: str) -> PlayGameState:
    return apply_legal_move(state, parse_move_uci(state.board, uci))


def apply_bot_move(state: PlayGameState, bot: ChessBot) -> PlayGameState:
    if board_is_over(state.board):
        return PlayGameState(
            board=state.board,
            user_color=state.user_color,
            preset_key=state.preset_key,
            last_move_uci=state.last_move_uci,
            instance_id=state.instance_id,
            pending_bot_move=False,
            resigned=state.resigned,
            baseline_temperature=state.baseline_temperature,
        )
    if state.board.turn == state.user_color:
        return PlayGameState(
            board=state.board,
            user_color=state.user_color,
            preset_key=state.preset_key,
            last_move_uci=state.last_move_uci,
            instance_id=state.instance_id,
            pending_bot_move=False,
            resigned=state.resigned,
            baseline_temperature=state.baseline_temperature,
        )

    move = bot.choose_move(state.board)
    state.board.push(move)
    return PlayGameState(
        board=state.board,
        user_color=state.user_color,
        preset_key=state.preset_key,
        last_move_uci=move.uci(),
        instance_id=state.instance_id + 1,
        pending_bot_move=False,
        resigned=state.resigned,
        baseline_temperature=state.baseline_temperature,
    )


def take_bot_move_analysis(bot: ChessBot) -> BotMoveAnalysis | None:
    """Return ``bot.last_move_analysis`` when present (baseline), else ``None``."""
    analysis = getattr(bot, "last_move_analysis", None)
    return analysis if isinstance(analysis, BotMoveAnalysis) else None


def choose_bot_move_uci(bot: ChessBot, fen: str) -> str:
    """Pick a legal move for ``fen`` and return its UCI (for background bot jobs)."""
    board = chess.Board(fen)
    return bot.choose_move(board).uci()


def parse_move_uci(board: chess.Board, uci: str) -> chess.Move:
    move = chess.Move.from_uci(uci)
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move from board: {uci!r}")
    return move


def game_status_message(state: PlayGameState) -> str | None:
    if state.resigned:
        return "You resigned. ChessBot wins."

    board = state.board
    user_color = state.user_color
    if not board_is_over(board):
        return None

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "Game over."

    if outcome.winner is None:
        return f"Draw ({outcome.termination.name.replace('_', ' ').lower()})."

    user_won_game = outcome.winner == user_color
    termination = outcome.termination.name.replace("_", " ").lower()
    if user_won_game:
        return f"You win by {termination}!"
    return f"You lose by {termination}."


def move_from_board_event(
    state: PlayGameState, event: dict[str, object] | None
) -> chess.Move | None:
    if event is None:
        return None
    uci = event.get("uci")
    if not isinstance(uci, str) or not uci:
        return None
    if event.get("kind") == "size":
        return None
    # Ignore stale component values from a previous board instance (common after rerun).
    raw_iid = event.get("instance_id")
    if raw_iid is not None:
        try:
            if int(raw_iid) != int(state.instance_id):
                return None
        except (TypeError, ValueError):
            return None
    return parse_move_uci(state.board, uci)


def apply_user_board_event(
    state: PlayGameState, event: dict[str, object] | None
) -> tuple[PlayGameState, str] | None:
    """Apply a legal user board event. Returns ``(new_state, uci)`` or ``None``."""
    if not is_user_turn(state):
        return None
    move = move_from_board_event(state, event)
    if move is None:
        return None
    return apply_legal_move(state, move), move.uci()


def bot_job_matches_state(job: dict[str, Any], state: PlayGameState) -> bool:
    return job.get("instance_id") == state.instance_id and job.get("fen") == state_fen(state)
