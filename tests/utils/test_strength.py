"""Game ending rules and the anchored Elo fit. No Stockfish process."""

from __future__ import annotations

import chess
import pytest

from chess_teacher.bots.arena import (
    fit_elo,
    is_one_sided,
    play_game,
    rate_subject,
    step_anchor,
    subject_point,
)
from chess_teacher.bots.base import ChessBot
from chess_teacher.bots.random_bot import RandomBot
from chess_teacher.utils.chess_utils.game_end import StopReason, board_is_over, stop_reason
from chess_teacher.utils.chess_utils.stockfish import StockfishEngine, elo_pick_depth
from streamlit_utils.play_game import game_status_message, is_game_finished, start_new_game


class _ScriptedBot(ChessBot):
    def __init__(self, ucis: list[str]) -> None:
        self._ucis = ucis
        self._index = 0
        self.name = "Scripted"

    def choose_move(self, board: chess.Board) -> chess.Move:
        uci = self._ucis[self._index % len(self._ucis)]
        self._index += 1
        return chess.Move.from_uci(uci)


class _IllegalBot(ChessBot):
    name = "Illegal"

    def choose_move(self, board: chess.Board) -> chess.Move:
        del board
        return chess.Move.from_uci("a1a2")


def _dance_to_start(times: int) -> chess.Board:
    """Knights out and back. ``times`` returns to the start position."""
    board = chess.Board()
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"]
    for _ in range(times):
        for uci in moves:
            board.push(chess.Move.from_uci(uci))
    return board


def test_threefold_ends_before_fivefold() -> None:
    once = _dance_to_start(1)
    assert not board_is_over(once)
    twice = _dance_to_start(2)
    stop = stop_reason(twice)
    assert stop is not None
    assert stop.reason == StopReason.THREEFOLD_REPETITION
    assert stop.result == "1/2-1/2"
    assert not twice.is_game_over()


def test_fifty_move_rule_is_claimable_and_a_pawn_move_resets_it() -> None:
    # Clock 99 is already a claim: the mover can play a non-capture, non-pawn
    # move that reaches 100. Clock 98 is not.
    not_yet = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 98 80")
    assert stop_reason(not_yet) is None
    claimable = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 99 80")
    stop = stop_reason(claimable)
    assert stop is not None
    assert stop.reason == StopReason.FIFTY_MOVES

    with_pawn = chess.Board("4k3/8/8/8/8/4P3/8/4K3 w - - 99 80")
    with_pawn.push(chess.Move.from_uci("e3e4"))
    assert with_pawn.halfmove_clock == 0
    assert stop_reason(with_pawn) is None


def test_ply_cap_stops_a_game_that_keeps_resetting_the_clock() -> None:
    board = chess.Board()
    board.push(chess.Move.from_uci("e2e4"))
    stop = stop_reason(board, max_plies=1)
    assert stop is not None
    assert stop.reason == StopReason.PLY_CAP


def test_knight_shuffle_ends_on_threefold_not_the_ply_cap() -> None:
    white = _ScriptedBot(["g1f3", "f3g1"])
    black = _ScriptedBot(["g8f6", "f6g8"])
    game = play_game(
        white,
        black,
        white_id="white",
        black_id="black",
        opening_id="start",
        max_plies=200,
    )
    assert game.reason == StopReason.THREEFOLD_REPETITION.value
    assert game.result == "1/2-1/2"
    assert game.ply_count < 20
    assert game.adjudicated is False
    assert "1/2-1/2" in game.pgn


def test_illegal_move_forfeits_instead_of_looping() -> None:
    game = play_game(
        _IllegalBot(),
        RandomBot(seed=0),
        white_id="bad",
        black_id="random",
        opening_id="start",
        max_plies=20,
    )
    assert game.reason == StopReason.ILLEGAL_MOVE.value
    assert game.result == "0-1"
    assert game.adjudicated is True
    assert game.ply_count == 0


def test_random_games_stay_inside_the_ply_cap() -> None:
    white = RandomBot(seed=1)
    black = RandomBot(seed=2)
    for _ in range(3):
        game = play_game(
            white,
            black,
            white_id="random-w",
            black_id="random-b",
            opening_id="start",
            max_plies=80,
        )
        assert game.ply_count <= 80
        assert game.reason


def test_play_ui_reports_threefold() -> None:
    state = start_new_game("White", "random")
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]:
        state.board.push(chess.Move.from_uci(uci))
    assert is_game_finished(state)
    assert game_status_message(state) == "Draw (threefold repetition)."


def test_anchor_steps_only_on_a_sweep() -> None:
    assert step_anchor(1500, [1.0] * 6) == 1900
    assert step_anchor(3000, [1.0] * 6) == 3190
    assert step_anchor(3190, [1.0] * 6) is None
    assert step_anchor(1500, [0.0] * 6) == 1320
    assert step_anchor(1320, [0.0] * 6) is None
    assert step_anchor(1500, [1.0] * 5 + [0.5]) is None
    assert is_one_sided([1.0] * 5) is False


def test_even_score_fits_the_anchor() -> None:
    results = [(1500.0, 1.0)] * 10 + [(1500.0, 0.0)] * 10
    elo, stderr = fit_elo(results)
    assert abs(elo - 1500.0) < 5.0
    assert 60.0 < stderr < 100.0


class _KnightDance(ChessBot):
    """Step a knight out and back, whichever color this bot is."""

    name = "KnightDance"

    def choose_move(self, board: chess.Board) -> chess.Move:
        if board.turn == chess.WHITE:
            uci = "g1f3" if chess.Move.from_uci("g1f3") in board.legal_moves else "f3g1"
        else:
            uci = "g8f6" if chess.Move.from_uci("g8f6") in board.legal_moves else "f6g8"
        return chess.Move.from_uci(uci)


def test_mixed_anchor_plays_the_full_sample() -> None:
    opponents: list[int] = []

    def opponent_for_elo(elo: int) -> ChessBot:
        opponents.append(elo)
        return _KnightDance()

    match = rate_subject(
        _KnightDance(),
        "subject",
        opponent_for_elo,
        anchor_elo=1500,
        n_games=4,
        openings=(("start", chess.STARTING_FEN),),
        max_plies=40,
        sweep_games=6,
    )
    assert opponents == [1500]
    assert len(match.games) == 4
    assert all(game.reason == StopReason.THREEFOLD_REPETITION.value for game in match.games)
    assert match.fit.anchor_set_id == "stockfish:elo:1500"
    assert match.fit.games_used == 4


class _WinningSubject(ChessBot):
    """Mate with white via Scholar's mate, and with black via Fool's mate."""

    name = "Winner"

    def choose_move(self, board: chess.Board) -> chess.Move:
        if board.turn == chess.WHITE:
            sequence = ("e2e4", "d1h5", "f1c4", "h5f7")
        else:
            sequence = ("e7e5", "d8h4")
        for uci in sequence:
            move = chess.Move.from_uci(uci)
            if move in board.legal_moves:
                return move
        raise AssertionError(f"winning sequence stalled at {board.fen()}")


class _LosingOpponent(ChessBot):
    """Walk into Scholar's mate as black, and into Fool's mate as white."""

    name = "Loser"

    def choose_move(self, board: chess.Board) -> chess.Move:
        if board.turn == chess.WHITE:
            sequence = ("f2f3", "g2g4")
        else:
            sequence = ("e7e5", "b8c6", "g8f6")
        for uci in sequence:
            move = chess.Move.from_uci(uci)
            if move in board.legal_moves:
                return move
        raise AssertionError(f"losing sequence stalled at {board.fen()}")


def test_a_sweep_walks_the_anchor_up_and_keeps_the_games() -> None:
    seen: list[int] = []

    def opponent_for_elo(elo: int) -> ChessBot:
        seen.append(elo)
        return _LosingOpponent()

    match = rate_subject(
        _WinningSubject(),
        "subject",
        opponent_for_elo,
        anchor_elo=1500,
        n_games=20,
        openings=(("start", chess.STARTING_FEN),),
        max_plies=20,
        sweep_games=6,
        elo_step=400,
    )
    assert seen == [1500, 1900, 2300, 2700, 3100, 3190]
    assert len(match.games) == 36
    assert all(subject_point(game, "subject") == 1.0 for game in match.games)
    assert match.fit.games_used == 36
    assert "stockfish:elo:1500" in match.fit.anchor_set_id
    assert match.fit.anchor_set_id.endswith("stockfish:elo:3190")


def test_opening_book_positions_are_legal_and_unfinished() -> None:
    from chess_teacher.bots.arena import OPENING_BOOK

    assert len(OPENING_BOOK) == 10
    for opening_id, fen in OPENING_BOOK:
        board = chess.Board(fen)
        assert board.is_valid()
        assert stop_reason(board) is None
        assert opening_id


def test_choose_move_does_not_probe_fen_with_a_second_engine() -> None:
    class _Raw:
        def set_fen_position(self, fen: str) -> None:
            self.fen = fen

        def get_best_move(self) -> str:
            return "e2e4"

        def is_fen_valid(self, fen: str) -> bool:
            del fen
            raise AssertionError("is_fen_valid boots a second engine")

    engine = StockfishEngine(depth=12)
    engine._engine = _Raw()  # type: ignore[assignment]
    move = engine.choose_move(chess.Board())
    assert move == chess.Move.from_uci("e2e4")


def test_scalar_eval_does_not_probe_fen_with_a_second_engine() -> None:
    class _Raw:
        def set_fen_position(self, fen: str) -> None:
            self.fen = fen

        def get_evaluation(self) -> dict[str, str | int]:
            return {"type": "cp", "value": 40}

        def is_fen_valid(self, fen: str) -> bool:
            del fen
            raise AssertionError("is_fen_valid boots a second engine")

    engine = StockfishEngine(depth=12)
    engine._engine = _Raw()  # type: ignore[assignment]
    score = engine.evaluate_white_pov_pawns(chess.STARTING_FEN)
    assert score == pytest.approx(0.4)


def test_elo_pick_depth_follows_the_stockfish_polynomial() -> None:
    assert elo_pick_depth(1320) == 1
    assert elo_pick_depth(1500) == 2
    assert elo_pick_depth(3190) == 19
