"""DB row classes for baseline models and training bookkeeping."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.general_utils import generate_ident_is_literal, get_current_datetime
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.table_data_class import TableDataClass

logger = get_logger()


class BaselineModelStatus(StrEnum):
    CANDIDATE = "candidate"
    PRODUCTION = "production"
    ARCHIVED = "archived"


BASELINE_TRAINING_SCOPE = "baseline"
PROCESSED_FLAG_BASELINE = "already_processed_baseline"
PROCESSED_FLAG_PERSONAL = "already_processed_personal"
PROCESSED_FLAGS = frozenset({PROCESSED_FLAG_BASELINE, PROCESSED_FLAG_PERSONAL})
ATTEMPT_COLUMN_BASELINE = "baseline_train_attempts"
ATTEMPT_COLUMN_PERSONAL = "personal_train_attempts"
ATTEMPT_COLUMNS = {
    PROCESSED_FLAG_BASELINE: ATTEMPT_COLUMN_BASELINE,
    PROCESSED_FLAG_PERSONAL: ATTEMPT_COLUMN_PERSONAL,
}


def eval_blob_is_candidate_style(eval_metrics: str | None) -> bool:
    """True when a metrics JSON blob is the current candidate-style head."""
    if not eval_metrics:
        return False
    try:
        blob = json.loads(eval_metrics)
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(blob, dict):
        return False
    from chess_teacher.pipelines.neural_network.candidate_eval import (
        MAX_CANDIDATES,
        MOVE_FEAT_DIM,
    )

    feat_dim = blob.get("move_feat_dim")
    if feat_dim is not None:
        try:
            if int(float(feat_dim)) != MOVE_FEAT_DIM:
                return False
        except (TypeError, ValueError):
            return False
    elif blob.get("head_candidate_style") == 1.0 or blob.get("head") == "candidate_style":
        # Legacy candidate_style without feat dim is incompatible with current feats.
        return False

    if blob.get("head_candidate_style") == 1.0 or blob.get("head") == "candidate_style":
        return True
    max_c = blob.get("max_candidates")
    if max_c is None:
        return False
    try:
        return int(float(max_c)) == MAX_CANDIDATES and feat_dim is not None
    except (TypeError, ValueError):
        return False


def require_processed_flag(flag_column: str) -> str:
    """Reject unknown processed-flag column names (SQL ident safety)."""
    if flag_column not in PROCESSED_FLAGS:
        raise ValueError(
            f"flag_column must be one of {sorted(PROCESSED_FLAGS)}, got {flag_column!r}"
        )
    return flag_column


def attempt_column_for_flag(flag_column: str) -> str:
    """Attempt counter that pairs with a processed flag. Ident-safe."""
    return ATTEMPT_COLUMNS[require_processed_flag(flag_column)]


@dataclass(frozen=True)
class BaselineModel(TableDataClass):
    id: str
    version: str
    trained_at: datetime
    mlflow_run_id: str | None = None
    model_uri: str | None = None
    status: BaselineModelStatus = BaselineModelStatus.CANDIDATE
    is_parent_baseline: bool = False
    parent_version: str | None = None
    data_cutoff_at: datetime | None = None
    eval_metrics: str | None = None
    git_commit_hash: str | None = None

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "baseline_models"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ("version",)

    @classmethod
    def latest_with_status(
        cls,
        db_client: DatabaseClient,
        status: BaselineModelStatus,
    ) -> BaselineModel | None:
        rows = cls.fetch_all_from_db(
            db_client,
            where=generate_ident_is_literal("status", status.value),
            order_by='"trained_at" DESC',
            limit=1,
        )
        return rows[0] if rows else None

    @classmethod
    def resolve_parent(cls, db_client: DatabaseClient) -> BaselineModel | None:
        """Latest candidate, else production (for incremental / cold-start)."""
        parent = cls.latest_with_status(db_client, BaselineModelStatus.CANDIDATE)
        if parent is not None:
            return parent
        return cls.latest_with_status(db_client, BaselineModelStatus.PRODUCTION)

    @classmethod
    def fetch_all_ordered(cls, db_client: DatabaseClient) -> list[BaselineModel]:
        """All baseline rows, newest first (any status)."""
        db_client.ensure_metadata(cls.get_metadata())
        return cls.fetch_all_from_db(db_client, order_by='"trained_at" DESC')

    @classmethod
    def fetch_by_version(cls, db_client: DatabaseClient, version: str) -> BaselineModel | None:
        db_client.ensure_metadata(cls.get_metadata())
        rows = cls.fetch_all_from_db(
            db_client,
            where=generate_ident_is_literal("version", version),
            limit=1,
        )
        return rows[0] if rows else None

    @classmethod
    def current_parent_baseline(cls, db_client: DatabaseClient) -> BaselineModel | None:
        """The platform model personal runs warm-start from, if one has been adopted."""
        rows = cls.fetch_all_from_db(
            db_client,
            where='"is_parent_baseline" IS TRUE',
            order_by='"trained_at" DESC',
            limit=1,
        )
        return rows[0] if rows else None

    def adopt_as_parent_baseline(self, db_client: DatabaseClient) -> BaselineModel:
        """Make this row the parent baseline. Does not change ``status``."""
        db_client.ensure_metadata(type(self).get_metadata())
        holders = type(self).fetch_all_from_db(
            db_client,
            where='"is_parent_baseline" IS TRUE',
        )
        for holder in holders:
            if holder.id == self.id:
                continue
            replace(holder, is_parent_baseline=False).save_to_db(db_client)
            logger.info("Cleared parent baseline version=%s", holder.version)
        adopted = replace(self, is_parent_baseline=True)
        adopted.save_to_db(db_client)
        logger.info("Adopted parent baseline version=%s", adopted.version)
        return adopted

    def looks_like_policy(self) -> bool:
        """Legacy fixed-vocab policy head (superseded by candidate_style)."""
        from chess_teacher.pipelines.neural_network.move_encoding import (
            POLICY_VOCAB_SIZE,
        )

        if not self.eval_metrics:
            return False
        try:
            blob = json.loads(self.eval_metrics)
        except (TypeError, json.JSONDecodeError):
            return False
        if not isinstance(blob, dict):
            return False
        if blob.get("head_candidate_style") == 1.0 or blob.get("head") == "candidate_style":
            return False
        if blob.get("head_policy") == 1.0 or blob.get("head") == "policy":
            return True
        vocab = blob.get("vocab_size")
        if vocab is None:
            return False
        try:
            return int(float(vocab)) == POLICY_VOCAB_SIZE
        except (TypeError, ValueError):
            return False

    def looks_like_candidate_style(self) -> bool:
        """True when eval_metrics suggest candidate-aware style head (current feat dim)."""
        return eval_blob_is_candidate_style(self.eval_metrics)

    @classmethod
    def next_version(cls, db_client: DatabaseClient) -> str:
        rows = cls.fetch_all_from_db(db_client, order_by='"trained_at" DESC', limit=50)
        max_n = 0
        for row in rows:
            if row.version.startswith("v") and row.version[1:].isdigit():
                max_n = max(max_n, int(row.version[1:]))
        return f"v{max_n + 1}"

    @staticmethod
    def current_git_commit() -> str | None:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    def promote_over(
        self,
        db_client: DatabaseClient,
        *,
        current_production: BaselineModel | None,
        eval_metrics: str | None = None,
    ) -> BaselineModel:
        """Archive ``current_production`` (if any) and mark this row production."""
        if current_production is not None and current_production.id != self.id:
            archived = replace(current_production, status=BaselineModelStatus.ARCHIVED)
            archived.save_to_db(db_client)
            logger.info(
                "Archived baseline version=%s (was production)",
                current_production.version,
            )
        promoted = replace(
            self,
            status=BaselineModelStatus.PRODUCTION,
            eval_metrics=eval_metrics if eval_metrics is not None else self.eval_metrics,
        )
        promoted.save_to_db(db_client)
        logger.info("Promoted baseline version=%s to production", promoted.version)
        return promoted


@dataclass(frozen=True)
class PersonalModel(TableDataClass):
    """Per-user model row. Same status vocabulary as platform models."""

    id: str
    user_id: str
    version: str
    trained_at: datetime
    mlflow_run_id: str | None = None
    model_uri: str | None = None
    status: BaselineModelStatus = BaselineModelStatus.CANDIDATE
    parent_version: str | None = None
    parent_kind: str | None = None
    parent_baseline_version: str | None = None
    eval_metrics: str | None = None
    git_commit_hash: str | None = None

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "personal_models"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ("user_id", "version")

    def looks_like_candidate_style(self) -> bool:
        return eval_blob_is_candidate_style(self.eval_metrics)

    @classmethod
    def latest_promotion_for_user(
        cls,
        db_client: DatabaseClient,
        user_id: str,
    ) -> PersonalModel | None:
        """Latest production row for this user."""
        return cls.latest_for_user(db_client, user_id, BaselineModelStatus.PRODUCTION)

    @classmethod
    def latest_for_user(
        cls,
        db_client: DatabaseClient,
        user_id: str,
        status: BaselineModelStatus,
    ) -> PersonalModel | None:
        where = (
            f"{generate_ident_is_literal('user_id', user_id)} AND "
            f"{generate_ident_is_literal('status', status.value)}"
        )
        rows = cls.fetch_all_from_db(
            db_client,
            where=where,
            order_by='"trained_at" DESC',
            limit=1,
        )
        return rows[0] if rows else None

    @classmethod
    def rows_for_user(cls, db_client: DatabaseClient, user_id: str) -> list[PersonalModel]:
        """Every personal row for this user, newest first."""
        return cls.fetch_all_from_db(
            db_client,
            where=generate_ident_is_literal("user_id", user_id),
            order_by='"trained_at" DESC',
        )

    @classmethod
    def next_version(cls, db_client: DatabaseClient, user_id: str) -> str:
        rows = cls.fetch_all_from_db(
            db_client,
            where=generate_ident_is_literal("user_id", user_id),
            order_by='"trained_at" DESC',
            limit=50,
        )
        max_n = 0
        for row in rows:
            if row.version.startswith("v") and row.version[1:].isdigit():
                max_n = max(max_n, int(row.version[1:]))
        return f"v{max_n + 1}"

    def promote_over(
        self,
        db_client: DatabaseClient,
        *,
        current_production: PersonalModel | None,
        eval_metrics: str | None = None,
    ) -> PersonalModel:
        """Archive this user's production row (if any) and mark this row production."""
        if current_production is not None and current_production.id != self.id:
            if current_production.user_id != self.user_id:
                raise ValueError(
                    "Refusing to archive a personal model from a different user "
                    f"({current_production.user_id} vs {self.user_id})"
                )
            archived = replace(current_production, status=BaselineModelStatus.ARCHIVED)
            archived.save_to_db(db_client)
            logger.info(
                "Archived personal user=%s version=%s (was production)",
                current_production.user_id,
                current_production.version,
            )
        promoted = replace(
            self,
            status=BaselineModelStatus.PRODUCTION,
            eval_metrics=eval_metrics if eval_metrics is not None else self.eval_metrics,
        )
        promoted.save_to_db(db_client)
        logger.info(
            "Promoted personal user=%s version=%s to production",
            promoted.user_id,
            promoted.version,
        )
        return promoted


@dataclass(frozen=True)
class TrainingState(TableDataClass):
    scope: str
    last_trained_data_cutoff: datetime | None = None
    last_min_data_check_at: datetime | None = None
    personal_queue_baseline: str | None = None
    model_tree_started_at: datetime | None = None

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "training_state"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ()

    @classmethod
    def for_scope(cls, db_client: DatabaseClient, scope: str) -> TrainingState:
        db_client.ensure_metadata(cls.get_metadata())
        rows = cls.fetch_all_from_db(
            db_client,
            where=generate_ident_is_literal("scope", scope),
            limit=1,
        )
        if rows:
            return rows[0]
        return cls(scope=scope)

    @classmethod
    def for_baseline(cls, db_client: DatabaseClient) -> TrainingState:
        return cls.for_scope(db_client, BASELINE_TRAINING_SCOPE)

    def with_check_at(self, checked_at: datetime | None = None) -> TrainingState:
        return replace(
            self,
            last_min_data_check_at=checked_at or get_current_datetime(),
        )

    def with_cutoff(self, cutoff: datetime, *, checked_at: datetime | None = None) -> TrainingState:
        return replace(
            self,
            last_trained_data_cutoff=cutoff,
            last_min_data_check_at=checked_at or get_current_datetime(),
        )

    def with_personal_queue_baseline(self, version: str) -> TrainingState:
        return replace(self, personal_queue_baseline=version)

    def with_model_tree_started_at(self, started_at: datetime) -> TrainingState:
        return replace(self, model_tree_started_at=started_at)


@dataclass(frozen=True)
class GameSplitAssignment(TableDataClass):
    """One game's train/val/test bucket for a split_version (see ``splits.py``)."""

    split_version: str
    game_id: str
    bucket: str
    assigned_at: datetime
    already_processed_baseline: datetime | None = None
    already_processed_personal: datetime | None = None
    baseline_train_attempts: int = 0
    personal_train_attempts: int = 0

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "game_split_assignments"

    @classmethod
    def get_metadata(cls):
        from chess_teacher.utils.table_set import metadata_for

        return metadata_for(cls)

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class StrengthGame(TableDataClass):
    id: str
    match_id: str
    game_index: int
    white_id: str
    black_id: str
    opening_id: str
    result: str
    reason: str
    ply_count: int
    pgn: str
    played_at: datetime
    adjudicated: bool = False

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "strength_games"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ("match_id", "game_index")


@dataclass(frozen=True)
class StrengthRating(TableDataClass):
    id: str
    bot_id: str
    anchor_set_id: str
    elo: float
    stderr: float
    games_used: int
    computed_at: datetime

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).parent / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "strength_ratings"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ("bot_id", "anchor_set_id", "computed_at")
