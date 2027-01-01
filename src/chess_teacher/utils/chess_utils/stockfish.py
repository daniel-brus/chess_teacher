from __future__ import annotations

import os
import subprocess
from contextlib import AbstractContextManager

import chess
from stockfish import Stockfish  # type: ignore[import-untyped]

from chess_teacher.utils.env_utils import (
    get_env_variable,
    get_optional_env_variable,
    get_stockfish_path,
)
from chess_teacher.utils.process_utils import WorkerSafeLogger

_DEFAULT_STOCKFISH_THREADS = 1
_DEFAULT_STOCKFISH_HASH_MB = 32
# Four one-thread engines were the fastest mix on the laptop bench.
# Extra engines slowed down once they shared cache and memory bandwidth.
MAX_STOCKFISH_WORKERS = 4
# Engine version whose scores the eval cache and the remote worker accept.
# Keep in step with STOCKFISH_TAG in the dockerfile.
STOCKFISH_ENGINE_NAME = "stockfish-19"
_QUIT_TIMEOUT_S = 5.0

_logger = WorkerSafeLogger(__name__)


def evaluation_to_white_pov_pawns(evaluation: dict[str, str | int], fen: str) -> float:
    """
    Convert a Stockfish evaluation dict to pawns from white's perspective.

    Mate scores map to ``±(100 - mate)`` pawns so deltas remain comparable.
    """
    board = chess.Board(fen)
    stm_is_white = board.turn == chess.WHITE
    eval_type = evaluation["type"]
    value = int(evaluation["value"])

    if eval_type == "cp":
        cp = value if stm_is_white else -value
        return cp / 100.0

    if eval_type == "mate":
        mate = value if stm_is_white else -value
        if mate == 0:
            return 0.0
        return (100.0 - abs(mate)) * (1.0 if mate > 0 else -1.0)

    raise ValueError(f"Unsupported Stockfish evaluation type: {eval_type!r}")


def game_over_white_pov_pawns(board: chess.Board) -> float:
    """Mate-style score from white's perspective when the position is already decided."""
    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return 0.0
    return 100.0 if outcome.winner == chess.WHITE else -100.0


# Polynomial from Stockfish ``Skill`` (search.h): UCI_Elo maps onto skill 0..19.
# The weakened move is chosen at depth ``1 + int(skill)``. Searching deeper
# does not change that move, and the limiter searches four lines.
_UCI_ELO_MIN = 1320
_UCI_ELO_MAX = 3190


def elo_pick_depth(elo: int) -> int:
    """Search depth at which Stockfish freezes a ``UCI_Elo`` move."""
    if elo < _UCI_ELO_MIN or elo > _UCI_ELO_MAX:
        raise ValueError(f"UCI_Elo must be inside {_UCI_ELO_MIN}..{_UCI_ELO_MAX}, got {elo}.")
    span = _UCI_ELO_MAX - _UCI_ELO_MIN
    unit = (elo - _UCI_ELO_MIN) / span
    level = ((37.2473 * unit - 40.8525) * unit + 22.2943) * unit - 0.311438
    level = min(19.0, max(0.0, level))
    return 1 + int(level)


def stockfish_worker_count(requested: int | None = None) -> int:
    """Stockfish processes for one eval batch.

    ``requested`` overrides ``STOCKFISH_WORKERS``. The result is never more than
    ``MAX_STOCKFISH_WORKERS``, and never more than the CPUs left after reserving
    one for the rest of the process.
    """
    if hasattr(os, "sched_getaffinity"):
        cpu_count = len(os.sched_getaffinity(0))
    else:
        cpu_count = os.cpu_count() or 1
    available = max(1, cpu_count - 1)
    limit = min(available, MAX_STOCKFISH_WORKERS)
    source = "requested"
    if requested is None:
        raw = get_optional_env_variable("STOCKFISH_WORKERS")
        source = "STOCKFISH_WORKERS" if raw else "default"
        requested = int(raw) if raw else limit
    workers = max(1, min(requested, limit))
    if workers < requested:
        _logger.warning(
            "Capping Stockfish workers from %s to %s (source=%s, cpus=%s, max=%s)",
            requested,
            workers,
            source,
            cpu_count,
            MAX_STOCKFISH_WORKERS,
        )
    else:
        _logger.info(
            "Using %s Stockfish worker(s) (source=%s, cpus=%s, max=%s)",
            workers,
            source,
            cpu_count,
            MAX_STOCKFISH_WORKERS,
        )
    return workers


def stockfish_uci_parameters(
    *,
    threads: int | None = None,
    hash_mb: int | None = None,
) -> dict[str, int]:
    """Per-engine UCI options for pooled evaluation (one Stockfish .exe per process)."""
    resolved_threads = threads or int(
        get_env_variable("STOCKFISH_THREADS_PER_ENGINE", str(_DEFAULT_STOCKFISH_THREADS))
    )
    resolved_hash = hash_mb or int(
        get_env_variable("STOCKFISH_HASH_MB", str(_DEFAULT_STOCKFISH_HASH_MB))
    )
    return {
        "Threads": max(1, resolved_threads),
        "Hash": max(1, resolved_hash),
    }


class StockfishEngine(AbstractContextManager["StockfishEngine"]):
    """Thin wrapper around the ``stockfish`` package with white-POV eval helpers.

    FENs are checked with python-chess. ``Stockfish.is_fen_valid`` is not used:
    it starts a second engine and runs a depth-10 search.
    """

    def __init__(
        self,
        *,
        depth: int = 12,
        elo: int | None = None,
        path: str | None = None,
        threads: int | None = None,
        hash_mb: int | None = None,
    ) -> None:
        self.elo = elo
        self.depth = elo_pick_depth(elo) if elo is not None else depth
        self.path = path or get_stockfish_path()
        self._uci_parameters = stockfish_uci_parameters(threads=threads, hash_mb=hash_mb)
        self._engine: Stockfish | None = None
        self.engine_name = STOCKFISH_ENGINE_NAME

    def __enter__(self) -> StockfishEngine:
        _logger.info(
            "Starting Stockfish engine path=%s depth=%s threads=%s hash_mb=%s",
            self.path,
            self.depth,
            self._uci_parameters["Threads"],
            self._uci_parameters["Hash"],
        )
        self._engine = Stockfish(
            path=self.path,
            depth=self.depth,
            parameters=self._uci_parameters,
        )
        major = self._engine.get_stockfish_major_version()
        minor = self._engine.get_stockfish_minor_version()
        self.engine_name = f"stockfish-{major}.{minor}" if minor else f"stockfish-{major}"
        if self.elo is not None:
            self._engine.set_elo_rating(self.elo)
            self._engine.set_depth(self.depth)
        return self

    def set_depth(self, depth: int) -> None:
        """Change the scalar search depth on an engine that is already running."""
        self.depth = depth
        self._require_engine().set_depth(depth)

    def __exit__(self, *args: object) -> None:
        if self._engine is None:
            return
        _logger.info("Stopping Stockfish engine path=%s", self.path)
        process = getattr(self._engine, "_stockfish", None)
        if process is None:
            self._engine = None
            return
        # ``send_quit_command`` waits forever on a wedged engine, so ask directly.
        try:
            if process.poll() is None and process.stdin is not None:
                process.stdin.write("quit\n")
                process.stdin.flush()
            process.wait(timeout=_QUIT_TIMEOUT_S)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            _logger.warning("Stockfish did not quit; killing it path=%s", self.path)
        self.kill()

    def kill(self) -> None:
        """Force-stop the engine process and release its pipes."""
        engine = self._engine
        self._engine = None
        process = getattr(engine, "_stockfish", None)
        if process is None:
            return
        if process.poll() is None:
            process.kill()
        process.wait()
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def evaluate_white_pov_pawns(self, fen: str) -> float | None:
        """Evaluate a single FEN; return ``None`` when the FEN string is unusable."""
        try:
            board = chess.Board(fen)
        except ValueError:
            _logger.warning("Invalid FEN for Stockfish evaluation: %s", fen)
            return None
        if board.is_game_over():
            return game_over_white_pov_pawns(board)

        engine = self._require_engine()
        engine.set_fen_position(fen)
        score = evaluation_to_white_pov_pawns(engine.get_evaluation(), fen)
        _logger.debug(
            "Stockfish evaluation depth=%s score=%s fen=%s",
            self.depth,
            score,
            fen,
        )
        return score

    def evaluate_all_legal_moves_white_pov(
        self,
        fen: str,
        *,
        num_nodes: int | None = None,
    ) -> dict[str, float]:
        """Score every legal move via one MultiPV search (white-POV pawns).

        Uses ``get_top_moves(n_legal)`` with ``turn_perspective=False`` so cp/mate
        are white-oriented. Prefer ``num_nodes`` for stable latency; when
        ``num_nodes`` is None/0, uses the engine's configured depth instead.

        Mate scores use the same ``±(100 - |mate|)`` convention as
        ``evaluation_to_white_pov_pawns``.
        """
        try:
            board = chess.Board(fen)
        except ValueError:
            _logger.warning("Invalid FEN for MultiPV candidate evals: %s", fen)
            return {}
        if board.is_game_over():
            return {}

        n_legal = board.legal_moves.count()
        if n_legal <= 0:
            return {}

        engine = self._require_engine()
        engine.set_fen_position(fen)
        previous_perspective = engine.get_turn_perspective()
        engine.set_turn_perspective(False)
        try:
            nodes = int(num_nodes) if num_nodes is not None else 0
            tops = engine.get_top_moves(n_legal, num_nodes=max(0, nodes))
            # stockfish package discards MultiPV lines when go stops before the
            # node budget (common on forced mates). Fall back to depth search.
            if not tops and nodes > 0:
                # Expected on short forced lines (e.g. K+Q vs K): the stockfish
                # package can drop MultiPV rows when go stops on the node budget.
                _logger.debug(
                    "MultiPV node-budget returned no moves (n_legal=%s); "
                    "retrying depth-limited MultiPV fen=%s",
                    n_legal,
                    fen,
                )
                tops = engine.get_top_moves(n_legal, num_nodes=0)
        finally:
            engine.set_turn_perspective(previous_perspective)

        out: dict[str, float] = {}
        for row in tops:
            uci = row.get("Move")
            if not isinstance(uci, str) or not uci:
                continue
            mate = row.get("Mate")
            cp = row.get("Centipawn")
            if mate is not None:
                mate_i = int(mate)
                if mate_i == 0:
                    out[uci] = 0.0
                else:
                    out[uci] = (100.0 - abs(mate_i)) * (1.0 if mate_i > 0 else -1.0)
            elif cp is not None:
                out[uci] = float(int(cp)) / 100.0
        if len(out) < n_legal:
            _logger.warning(
                "MultiPV returned %s/%s legal moves fen=%s nodes=%s",
                len(out),
                n_legal,
                fen,
                num_nodes,
            )
        _logger.debug(
            "Stockfish MultiPV candidates n=%s nodes=%s depth=%s fen=%s",
            len(out),
            num_nodes,
            self.depth,
            fen,
        )
        return out

    def _require_engine(self) -> Stockfish:
        if self._engine is None:
            raise RuntimeError("StockfishEngine is not active; use it as a context manager.")
        return self._engine

    def choose_move(self, board: chess.Board) -> chess.Move:
        """Return Stockfish's best move for ``board``."""
        if board.outcome(claim_draw=True) is not None:
            raise ValueError("Cannot choose a move in a finished game.")
        fen = board.fen(en_passant="fen")
        engine = self._require_engine()
        engine.set_fen_position(fen)
        best_uci = engine.get_best_move()
        if best_uci is None:
            raise RuntimeError("Stockfish returned no legal move.")
        move = chess.Move.from_uci(best_uci)
        if move not in board.legal_moves:
            raise RuntimeError(f"Stockfish move {best_uci!r} is not legal in python-chess.")
        return move
