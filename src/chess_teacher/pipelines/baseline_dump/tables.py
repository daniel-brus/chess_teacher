"""Dump tables reuse the live row classes and only change their metadata file."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from chess_teacher.pipelines.ingestion.raw_games import RawGame
from chess_teacher.pipelines.neural_network.data.models import GameSplitAssignment
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.platform.account import Account
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.general_utils import generate_ident_is_literal
from chess_teacher.utils.table_data_class import TableDataClass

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


@dataclass(frozen=True)
class DumpBucketBaseline(TableDataClass):
    """One trained rating-band baseline. Live play does not read this table."""

    id: str
    speed: str
    bucket: str
    version: str
    model_uri: str
    trained_at: datetime
    mlflow_run_id: str | None = None
    eligible: bool = False
    suite_passed: bool | None = None
    suite_blunder_rate: float | None = None
    suite_best_move_rate: float | None = None
    arena_elo: float | None = None
    arena_stderr: float | None = None
    arena_anchor_elo: int | None = None

    @classmethod
    def get_yaml_path(cls) -> Path:
        return _DUMP_METADATA

    @classmethod
    def get_key(cls) -> str:
        return "bucket_baselines"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ("speed", "bucket", "version")

    @classmethod
    def fetch_latest(
        cls,
        db_client: DatabaseClient,
        *,
        speed: str,
        bucket: str,
    ) -> DumpBucketBaseline | None:
        db_client.ensure_metadata(cls.get_metadata())
        where = (
            f"{generate_ident_is_literal('speed', speed)} AND "
            f"{generate_ident_is_literal('bucket', bucket)}"
        )
        rows = cls.fetch_all_from_db(
            db_client,
            where=where,
            order_by='"trained_at" DESC',
            limit=1,
        )
        return rows[0] if rows else None
