"""Play two bots and turn the scores into an anchored Elo.

Games end on the rules in ``game_end`` (including threefold and the 50-move
rule) and on a ply cap. The cap is a cost bound: with those rules a game is
already finite, but pawn moves reset the 50-move clock and the theoretical
maximum is thousands of moves.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import uuid4

import chess
import chess.pgn

from chess_teacher.bots.base import ChessBot
from chess_teacher.utils.chess_utils.game_end import (
    DEFAULT_MAX_PLIES,
    GameStop,
    StopReason,
    forfeit_stop,
    stop_reason,
)

# Stockfish UCI_Elo bounds. A step that would leave this band stops.
UCI_ELO_MIN = 1320
UCI_ELO_MAX = 3190
ELO_STEP = 400
SWEEP_GAMES = 6

OpeningBook = Sequence[tuple[str, str]]

# Cut in a few moves past the start so both sides have left book-less symmetry.
# Each line is a legal position produced from its opening moves.
OPENING_BOOK: OpeningBook = (
    ("italian", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("ruy", "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"),
    ("queens_gambit", "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
    ("slav", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 2 4"),
    ("sicilian", "rnbqkbnr/pp2pppp/3p4/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 0 4"),
    ("french", "rnbqkb1r/ppp2ppp/4pn2/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4"),
    ("caro_kann", "rnbqkbnr/pp2pppp/2p5/8/3Pp3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4"),
    ("kings_indian", "rnbqk2r/ppppppbp/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
    ("english", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2P5/2N2N2/PP1PPPPP/R1BQKB1R w KQkq - 4 4"),
    ("queens_indian", "rnbqkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4"),
)


@dataclass(frozen=True)
class FinishedGame:
    white_id: str
    black_id: str
    opening_id: str
    result: str
    reason: str
    ply_count: int
    adjudicated: bool
    pgn: str


@dataclass(frozen=True)
class RatingFit:
    elo: float
    stderr: float
    games_used: int
    anchor_set_id: str


@dataclass(frozen=True)
class SubjectMatch:
    subject_id: str
    match_id: str
    games: tuple[FinishedGame, ...]
    fit: RatingFit


def play_game(
    white: ChessBot,
    black: ChessBot,
    *,
    white_id: str,
    black_id: str,
    opening_id: str,
    fen: str | None = None,
    max_plies: int = DEFAULT_MAX_PLIES,
) -> FinishedGame:
    """Play one game. Reuses the bots; the caller closes them."""
    start_fen = fen or chess.STARTING_FEN
    board = chess.Board(start_fen)
    stop: GameStop | None = None
    # One past the cap so a missed stop condition cannot spin.
    for _ in range(max_plies + 1):
        stop = stop_reason(board, max_plies=max_plies)
        if stop is not None:
            break
        mover = white if board.turn == chess.WHITE else black
        move = mover.choose_move(board)
        if move not in board.legal_moves:
            stop = forfeit_stop(board)
            break
        board.push(move)
    else:
        stop = stop_reason(board, max_plies=max_plies)
    if stop is None:
        stop = GameStop(
            result="1/2-1/2",
            reason=StopReason.PLY_CAP,
            winner=None,
            adjudicated=True,
        )
    return FinishedGame(
        white_id=white_id,
        black_id=black_id,
        opening_id=opening_id,
        result=stop.result,
        reason=stop.reason.value,
        ply_count=board.ply(),
        adjudicated=stop.adjudicated,
        pgn=_pgn(board, stop.result),
    )


def subject_point(game: FinishedGame, subject_id: str) -> float:
    """Points scored by ``subject_id`` in one game (draw = 1/2)."""
    if game.result == "1/2-1/2":
        return 0.5
    white_won = game.result == "1-0"
    subject_is_white = game.white_id == subject_id
    if subject_is_white:
        return 1.0 if white_won else 0.0
    return 0.0 if white_won else 1.0


def is_one_sided(points: Sequence[float], *, minimum: int = SWEEP_GAMES) -> bool:
    """True when every game so far is a win for the same side, with no draws."""
    if len(points) < minimum:
        return False
    return all(point == 1.0 for point in points) or all(point == 0.0 for point in points)


def step_anchor(
    elo: int,
    points: Sequence[float],
    *,
    step: int = ELO_STEP,
    minimum: int = SWEEP_GAMES,
) -> int | None:
    """Next ``UCI_Elo`` after a sweep, or ``None`` when this anchor can stay.

    A sweep has no finite Elo. Move the opponent by ``step`` toward the side
    that is winning, and keep the games. Hitting 1320 or 3190 stops the walk.
    """
    if not is_one_sided(points, minimum=minimum):
        return None
    direction = 1 if points[-1] == 1.0 else -1
    nxt = min(UCI_ELO_MAX, max(UCI_ELO_MIN, elo + direction * step))
    if nxt == elo:
        return None
    return nxt


def fit_elo(results: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Maximum-likelihood Elo and its standard error.

    Each item is ``(opponent_elo, points)`` with points in {0, 0.5, 1}.
    The search is clamped to 800 Elo past the weakest and strongest opponent,
    which is where a sweep would otherwise run off to infinity.
    """
    if not results:
        raise ValueError("fit_elo needs at least one game.")
    lo = min(opponent for opponent, _ in results) - 800.0
    hi = max(opponent for opponent, _ in results) + 800.0

    def nll(elo: float) -> float:
        total = 0.0
        for opponent, points in results:
            expected = 1.0 / (1.0 + 10.0 ** ((opponent - elo) / 400.0))
            expected = min(max(expected, 1e-6), 1.0 - 1e-6)
            total -= points * math.log(expected) + (1.0 - points) * math.log(1.0 - expected)
        return total

    for _ in range(60):
        left = lo + (hi - lo) / 3.0
        right = hi - (hi - lo) / 3.0
        if nll(left) < nll(right):
            hi = right
        else:
            lo = left
    elo = (lo + hi) / 2.0
    curvature = nll(elo + 1.0) - 2.0 * nll(elo) + nll(elo - 1.0)
    stderr = math.inf if curvature <= 1e-12 else 1.0 / math.sqrt(curvature)
    return elo, stderr


def rate_subject(
    subject: ChessBot,
    subject_id: str,
    opponent_for_elo: Callable[[int], ChessBot],
    *,
    anchor_elo: int,
    n_games: int = 100,
    openings: OpeningBook = OPENING_BOOK,
    max_plies: int = DEFAULT_MAX_PLIES,
    sweep_games: int = SWEEP_GAMES,
    elo_step: int = ELO_STEP,
    match_id: str | None = None,
) -> SubjectMatch:
    """Play ``subject`` against Stockfish at ``anchor_elo``, stepping on a sweep.

    The full ``n_games`` sample is played only against an anchor that produces
    a mixed score. A 6-0 (or 0-6) probe steps the anchor by 400 Elo and keeps
    those games. ``UCI_Elo`` opponents are stochastic, so repeating an opening
    is a new game. Two greedy neural bots are not: repeats of the same opening
    and colors are the same game.
    """
    if n_games < 1:
        raise ValueError("n_games must be positive.")
    if not openings:
        raise ValueError("openings must not be empty.")
    if not UCI_ELO_MIN <= anchor_elo <= UCI_ELO_MAX:
        raise ValueError(f"anchor_elo must be inside {UCI_ELO_MIN}..{UCI_ELO_MAX}.")

    resolved_match_id = match_id or uuid4().hex
    elo = anchor_elo
    games: list[FinishedGame] = []
    scored: list[tuple[float, float]] = []
    anchors: list[str] = []

    while True:
        opponent_id = f"stockfish:elo:{elo}"
        if opponent_id not in anchors:
            anchors.append(opponent_id)
        opponent = opponent_for_elo(elo)
        batch_points: list[float] = []
        try:
            index = 0
            while len(batch_points) < n_games:
                opening_id, fen = openings[(index // 2) % len(openings)]
                subject_white = index % 2 == 0
                index += 1
                if subject_white:
                    game = play_game(
                        subject,
                        opponent,
                        white_id=subject_id,
                        black_id=opponent_id,
                        opening_id=opening_id,
                        fen=fen,
                        max_plies=max_plies,
                    )
                else:
                    game = play_game(
                        opponent,
                        subject,
                        white_id=opponent_id,
                        black_id=subject_id,
                        opening_id=opening_id,
                        fen=fen,
                        max_plies=max_plies,
                    )
                games.append(game)
                point = subject_point(game, subject_id)
                batch_points.append(point)
                scored.append((float(elo), point))
                if is_one_sided(batch_points, minimum=sweep_games):
                    break
        finally:
            opponent.close()

        nxt = step_anchor(elo, batch_points, step=elo_step, minimum=sweep_games)
        if nxt is None:
            break
        elo = nxt

    fitted, stderr = fit_elo(scored)
    return SubjectMatch(
        subject_id=subject_id,
        match_id=resolved_match_id,
        games=tuple(games),
        fit=RatingFit(
            elo=fitted,
            stderr=stderr,
            games_used=len(scored),
            anchor_set_id="+".join(anchors),
        ),
    )


def _pgn(board: chess.Board, result: str) -> str:
    game = chess.pgn.Game.from_board(board)
    game.headers["Result"] = result
    return str(game)
