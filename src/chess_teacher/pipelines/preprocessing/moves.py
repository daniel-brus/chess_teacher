from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.table_data_class import TableDataClass

logger = get_logger()


@dataclass(frozen=True)
class Move(TableDataClass):
    move_id: str
    game_id: str
    account_id: str
    move_nr: int
    ply: int
    move_san: str
    move_uci: str
    fen_before: str
    fen_after: str
    previous_opponent_move_san: str | None = None
    previous_opponent_move_uci: str | None = None
    opponent_move_was_capture: bool = False

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "moves"

    @classmethod
    def get_metadata(cls):
        from chess_teacher.utils.table_set import metadata_for

        return metadata_for(cls)

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ("game_id", "move_nr")


@dataclass(frozen=True)
class MoveCharacteristics(TableDataClass):
    move_id: str
    game_id: str
    account_id: str
    evaluation_after: float | None = None
    evaluation_before: float | None = None
    evaluation_delta: float | None = None
    material_balance_after: float | None = None
    material_balance_before: float | None = None
    material_balance_delta: float | None = None
    vertical_openness_after: float | None = None
    vertical_openness_delta: float | None = None
    diagonal_openness_after: float | None = None
    diagonal_openness_delta: float | None = None
    pawn_tension_after: float | None = None
    pawn_tension_delta: float | None = None
    white_legal_moves_after: float | None = None
    white_legal_moves_delta: float | None = None
    black_legal_moves_after: float | None = None
    black_legal_moves_delta: float | None = None
    white_king_safety_after: float | None = None
    white_king_safety_delta: float | None = None
    black_king_safety_after: float | None = None
    black_king_safety_delta: float | None = None
    white_mean_rank_after: float | None = None
    white_mean_rank_delta: float | None = None
    black_mean_rank_after: float | None = None
    black_mean_rank_delta: float | None = None
    white_attack_pressure_after: float | None = None
    white_attack_pressure_delta: float | None = None
    black_attack_pressure_after: float | None = None
    black_attack_pressure_delta: float | None = None
    white_hanging_value_after: float | None = None
    white_hanging_value_delta: float | None = None
    black_hanging_value_after: float | None = None
    black_hanging_value_delta: float | None = None
    white_pin_value_after: float | None = None
    white_pin_value_delta: float | None = None
    black_pin_value_after: float | None = None
    black_pin_value_delta: float | None = None
    is_capture: bool = False
    is_castle: bool = False
    gave_check: bool = False
    created_fork: bool = False
    is_promotion: bool = False
    is_en_passant: bool = False
    is_recapture: bool = False
    is_in_check_before: bool = False
    user_has_hanging_piece_before: bool = False
    opponent_has_hanging_piece_before: bool = False
    has_castling_rights_before: bool = False
    is_opening: bool = False
    is_middle_game: bool = False
    is_end_game: bool = False
    previous_opponent_move_san: str | None = None
    previous_opponent_move_uci: str | None = None
    opponent_move_was_capture: bool = False
    candidate_evaluations: dict[str, Any] | None = None

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "move_characteristics"

    @classmethod
    def get_metadata(cls):
        from chess_teacher.utils.table_set import metadata_for

        return metadata_for(cls)

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ()

    # Stockfish-backed columns filled by EnrichExpensiveMoveCharacteristicsStep.
    _EXPENSIVE_NULLABLE_COLUMNS: ClassVar[tuple[str, ...]] = (
        "evaluation_after",
        "candidate_evaluations",
    )

    @classmethod
    def sql_expensive_complete(cls, alias: str = "mc") -> str:
        """SQL fragment: row has all expensive Stockfish columns filled."""
        prefix = f"{alias}." if alias else ""
        return " AND ".join(
            f"{prefix}{column} IS NOT NULL" for column in cls._EXPENSIVE_NULLABLE_COLUMNS
        )

    @classmethod
    def sql_expensive_incomplete(cls, alias: str = "mc") -> str:
        """SQL fragment: row still missing at least one expensive Stockfish column."""
        prefix = f"{alias}." if alias else ""
        return (
            "("
            + " OR ".join(f"{prefix}{column} IS NULL" for column in cls._EXPENSIVE_NULLABLE_COLUMNS)
            + ")"
        )

    def is_expensive_complete(self) -> bool:
        """True when Stockfish evaluation and candidate_evaluations are both present."""
        return self.evaluation_after is not None and self.candidate_evaluations is not None

    @classmethod
    def _coerce_field_value(cls, field_name: str, value: Any) -> Any:
        if field_name == "candidate_evaluations":
            return _coerce_candidate_evaluations(value)
        return super()._coerce_field_value(field_name, value)


def _coerce_candidate_evaluations(raw: Any) -> dict[str, Any] | None:
    """Normalize jsonb / JSON string from Postgres into a plain dict."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Invalid candidate_evaluations JSON string")
            return None
    if not isinstance(raw, dict):
        return None
    return raw
