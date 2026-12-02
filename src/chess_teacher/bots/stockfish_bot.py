from __future__ import annotations

import time

import chess

from chess_teacher.bots.base import ChessBot
from chess_teacher.utils.chess_utils import StockfishEngine
from chess_teacher.utils.logging import get_logger

logger = get_logger()


class StockfishBot(ChessBot):
    """Stockfish-backed bot at a fixed search depth."""

    name = "Stockfish"

    def __init__(
        self,
        depth: int | None = None,
        *,
        elo: int | None = None,
        path: str | None = None,
        threads: int | None = None,
        hash_mb: int | None = None,
    ) -> None:
        if (depth is None) == (elo is None):
            raise ValueError("StockfishBot needs exactly one of depth or elo.")
        self.elo = elo
        if elo is not None:
            self.name = f"Stockfish {elo}"
        self._engine = StockfishEngine(
            depth=12 if depth is None else depth,
            elo=elo,
            path=path,
            threads=threads,
            hash_mb=hash_mb,
        )
        self.depth = self._engine.depth
        self._engine.__enter__()

    def choose_move(self, board: chess.Board) -> chess.Move:
        t0 = time.monotonic()
        move = self._engine.choose_move(board)
        logger.info(
            "Stockfish choose_move depth=%s duration_s=%.2f pick=%s",
            self.depth,
            time.monotonic() - t0,
            move.uci(),
        )
        return move

    def close(self) -> None:
        self._engine.__exit__(None, None, None)
