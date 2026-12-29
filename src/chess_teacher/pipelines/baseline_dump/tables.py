"""Dump tables reuse the live row classes and only change their metadata file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from chess_teacher.pipelines.game_tables import GameTableSet
from chess_teacher.pipelines.ingestion.raw_games import RawGame
from chess_teacher.pipelines.neural_network.models import GameSplitAssignment
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.platform.account import Account

_DUMP_METADATA = Path(__file__).parent / "metadata.yml"


@dataclass
class DumpAccount(Account):
    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA


@dataclass(frozen=True)
class DumpRawGame(RawGame):
    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA


@dataclass(frozen=True)
class DumpGame(Game):
    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA


@dataclass(frozen=True)
class DumpMove(Move):
    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA


@dataclass(frozen=True)
class DumpMoveCharacteristics(MoveCharacteristics):
    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA


@dataclass(frozen=True)
class DumpGameSplitAssignment(GameSplitAssignment):
    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA


def dump_game_tables() -> GameTableSet:
    return GameTableSet(
        accounts=DumpAccount,
        raw_games=DumpRawGame,
        games=DumpGame,
        moves=DumpMove,
        characteristics=DumpMoveCharacteristics,
        splits=DumpGameSplitAssignment,
    )
