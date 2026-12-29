"""Dataclass set a game pipeline reads and writes.

Live runs use the original tables. A dump run passes the dump subclasses,
which keep the same fields and point at copied metadata.
"""

from __future__ import annotations

from dataclasses import dataclass

from chess_teacher.pipelines.ingestion.raw_games import RawGame
from chess_teacher.pipelines.neural_network.models import GameSplitAssignment
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.platform.account import Account


@dataclass(frozen=True)
class GameTableSet:
    accounts: type[Account]
    raw_games: type[RawGame]
    games: type[Game]
    moves: type[Move]
    characteristics: type[MoveCharacteristics]
    splits: type[GameSplitAssignment]


def live_game_tables() -> GameTableSet:
    return GameTableSet(
        accounts=Account,
        raw_games=RawGame,
        games=Game,
        moves=Move,
        characteristics=MoveCharacteristics,
        splits=GameSplitAssignment,
    )
