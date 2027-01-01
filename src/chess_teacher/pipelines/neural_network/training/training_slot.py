"""One global slot for neural training, plus the host-memory check."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.env_utils import get_optional_env_variable
from chess_teacher.utils.general_utils import (
    as_utc,
    generate_ident_is_literal,
    quote_ident,
    quote_literal,
)
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PartialRunError
from chess_teacher.utils.process_utils import snapshot_host_pressure
from chess_teacher.utils.table_data_class import TableDataClass

logger = get_logger()

GLOBAL_TRAINING_SLOT = "global"
# A fit is well under an hour. Three hours lets a killed holder go stale
# without handing the slot to a second fit that is still running.
TRAINING_SLOT_STALE_AFTER = timedelta(hours=3)
# Stop waiting before the 6-hour per-user pipeline lock expires.
TRAINING_SLOT_WAIT_LIMIT = timedelta(hours=4)
# When the slot is free but MemAvailable stays low, bail quickly so waiting
# pods die and free RAM. The long wait above is for a busy slot only.
TRAINING_SLOT_MEMORY_WAIT_LIMIT = timedelta(minutes=10)
TRAINING_SLOT_POLL_SECONDS = 30.0
# Low-priority runs give up waiting well before their 24-hour pipeline lock ends.
LOW_PRIORITY_WAIT_LIMIT = timedelta(hours=12)
# A waiting regular run refreshes this marker on every poll. Low-priority runs
# leave the slot alone while the marker is fresh, even when the slot is free.
WAITING_MARKER = "waiting"
WAITING_MARKER_TTL = timedelta(minutes=3)

# The wait runs after this pipeline is already resident, so MemAvailable is
# the budget for the TensorFlow child. Loading the hybrid model drops that
# budget. Prod fits that started with about 950 MB still free were OOM-killed
# on the 4 GB node (Nov 2026). Issue #129 measured ~500 MB drop after load
# (pre-check ~1410 MB → fit check ~900 MB), so the pre-check must leave the
# fit floor after that drop.
DEFAULT_MIN_FIT_MEM_AVAILABLE_MB = 1000.0
EXPECTED_MODEL_LOAD_DROP_MB = 500.0
DEFAULT_MIN_PIPELINE_MEM_AVAILABLE_MB = (
    DEFAULT_MIN_FIT_MEM_AVAILABLE_MB + EXPECTED_MODEL_LOAD_DROP_MB
)
MIN_PIPELINE_MEM_AVAILABLE_MB_ENV = "PIPELINE_MIN_MEM_AVAILABLE_MB"
# Checked again after the weights are in memory, before Keras allocates the
# training step. Keep this floor at 1000 MB or higher; do not lower it.
MIN_FIT_MEM_AVAILABLE_MB_ENV = "PIPELINE_MIN_FIT_MEM_AVAILABLE_MB"


@dataclass(frozen=True)
class TrainingSlotRecord(TableDataClass):
    """Single-row lock. ``holder_run_id`` empty means the slot is free."""

    slot_name: str
    holder_run_id: str | None = None
    acquired_at: datetime | None = None

    @classmethod
    def get_yaml_path(cls) -> Path:
        return Path(__file__).resolve().parents[1] / "metadata.yml"

    @classmethod
    def get_key(cls) -> str:
        return "training_slot"

    @classmethod
    def get_id_hash_columns(cls) -> tuple[str, ...]:
        return ()


class PartialTrainingError(PartialRunError):
    """A warranted fit did not finish. The pipeline stores partial and skips the rest."""


class FitMemoryError(PartialTrainingError):
    """Starting or continuing a Keras fit would OOM-kill the host."""


def _positive_mb(env_name: str, default: float) -> float:
    raw = get_optional_env_variable(env_name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %.0f.", env_name, raw, default)
        return default
    if value <= 0:
        logger.warning("%s=%s is below 1; using %.0f.", env_name, value, default)
        return default
    return value


def min_pipeline_mem_available_mb() -> float:
    """Minimum host MemAvailable before the TensorFlow child may start."""
    return _positive_mb(
        MIN_PIPELINE_MEM_AVAILABLE_MB_ENV,
        DEFAULT_MIN_PIPELINE_MEM_AVAILABLE_MB,
    )


def min_fit_mem_available_mb() -> float:
    """Minimum host MemAvailable after the model is loaded, before a fit step."""
    return _positive_mb(MIN_FIT_MEM_AVAILABLE_MB_ENV, DEFAULT_MIN_FIT_MEM_AVAILABLE_MB)


def pipeline_host_has_memory() -> bool:
    """True when MemAvailable can hold another training fit.

    An unreadable MemAvailable does not block the fit.
    """
    available = snapshot_host_pressure().mem_available_mb
    minimum = min_pipeline_mem_available_mb()
    if available is None:
        logger.warning("MemAvailable unreadable; allowing a training fit.")
        return True
    ok = available >= minimum
    logger.info(
        "Training memory check mem_available_mb=%.0f minimum_mb=%.0f ok=%s",
        available,
        minimum,
        ok,
    )
    return ok


def fit_host_has_memory() -> bool:
    """True when MemAvailable can take another hybrid fit step.

    An unreadable MemAvailable does not block the fit.
    """
    available = snapshot_host_pressure().mem_available_mb
    minimum = min_fit_mem_available_mb()
    if available is None:
        logger.warning("MemAvailable unreadable; allowing Keras fit.")
        return True
    ok = available >= minimum
    logger.info(
        "Fit memory check mem_available_mb=%.0f minimum_mb=%.0f ok=%s",
        available,
        minimum,
        ok,
    )
    return ok


class DbTrainingSlot:
    """Postgres-backed global training slot."""

    def __init__(self, db_client: DatabaseClient) -> None:
        self._db = db_client

    def try_acquire(self, holder_run_id: str, *, now: datetime, low_priority: bool = False) -> bool:
        """Take the slot when it is free, already ours, or older than the stale window.

        A regular run that finds the slot taken marks itself as waiting. A
        low-priority run only takes the slot while no such marker is fresh.
        """
        self._ensure_row()
        metadata = TrainingSlotRecord.get_metadata()
        stale_before = as_utc(now) - TRAINING_SLOT_STALE_AFTER
        stale_clause = (
            f"{quote_ident('acquired_at')} < {quote_literal(stale_before.isoformat())}::timestamptz"
        )
        where = " AND ".join([
            generate_ident_is_literal("slot_name", GLOBAL_TRAINING_SLOT),
            "("
            + " OR ".join([
                generate_ident_is_literal("holder_run_id", None),
                generate_ident_is_literal("holder_run_id", holder_run_id),
                stale_clause,
            ])
            + ")",
        ])
        if low_priority:
            fresh_after = as_utc(now) - WAITING_MARKER_TTL
            where += (
                f" AND NOT EXISTS (SELECT 1 FROM {metadata.qualified_name_sql()} AS waiter"
                f" WHERE waiter.slot_name = {quote_literal(WAITING_MARKER)}"
                f" AND waiter.acquired_at >= {quote_literal(fresh_after.isoformat())}::timestamptz)"
            )
        affected = self._db.update_where(
            metadata,
            {"holder_run_id": holder_run_id, "acquired_at": as_utc(now)},
            where,
        )
        if low_priority:
            return affected == 1
        if affected == 1:
            self._clear_waiting(holder_run_id)
            return True
        self._mark_waiting(holder_run_id, now)
        return False

    def _mark_waiting(self, run_id: str, now: datetime) -> None:
        TrainingSlotRecord(slot_name=WAITING_MARKER).save_new_to_db(self._db)
        self._db.update_where(
            TrainingSlotRecord.get_metadata(),
            {"holder_run_id": run_id, "acquired_at": as_utc(now)},
            generate_ident_is_literal("slot_name", WAITING_MARKER),
        )

    def _clear_waiting(self, run_id: str) -> None:
        self._db.update_where(
            TrainingSlotRecord.get_metadata(),
            {"holder_run_id": None, "acquired_at": None},
            " AND ".join([
                generate_ident_is_literal("slot_name", WAITING_MARKER),
                generate_ident_is_literal("holder_run_id", run_id),
            ]),
        )

    def release(self, holder_run_id: str) -> None:
        """Drop the slot only when this run still holds it."""
        where = " AND ".join([
            generate_ident_is_literal("slot_name", GLOBAL_TRAINING_SLOT),
            generate_ident_is_literal("holder_run_id", holder_run_id),
        ])
        self._db.update_where(
            TrainingSlotRecord.get_metadata(),
            {"holder_run_id": None, "acquired_at": None},
            where,
        )
        self._clear_waiting(holder_run_id)

    def _ensure_row(self) -> None:
        TrainingSlotRecord(slot_name=GLOBAL_TRAINING_SLOT).save_new_to_db(self._db)
