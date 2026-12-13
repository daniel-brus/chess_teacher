"""Pipeline framework: Pipeline and PipelineStep base classes."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from chess_teacher.utils.db.client import DatabaseClient, get_db_client
from chess_teacher.utils.exception_utils import (
    AdapterClientError,
    DatabaseError,
    FileError,
    PipelineError,
    PipelineLockError,
    TransformationError,
)
from chess_teacher.utils.general_utils import (
    as_utc,
    generate_ident_is_literal,
    get_current_datetime,
)
from chess_teacher.utils.logging import EnhancedLogger, get_logger
from chess_teacher.utils.object_storage.base import ObjectStorage
from chess_teacher.utils.object_storage.factory import get_raw_storage
from chess_teacher.utils.object_storage.health import check_raw_storage_health
from chess_teacher.utils.pipeline_utils.pipeline_helpers import (
    PartialRunError,
    PipelineResult,
    PipelineRunResult,
    PipelineRunStepResult,
    ProgressWindow,
    StepResult,
)
from chess_teacher.utils.pipeline_utils.step_process import StepProcess, StepProcessError
from chess_teacher.utils.process_utils import snapshot_host_pressure

# Sentinel value for finished_at column to signal an active (locked) run.
_LOCK_EPOCH: datetime = datetime(1970, 1, 1, tzinfo=UTC)

# Default stale-lock timeout.
_DEFAULT_LOCK_TIMEOUT_HOURS: float = 1.0

# Default exceptions that should not be retried.
_DEFAULT_NO_RETRY_ON: tuple[type[Exception], ...] = (
    ValueError,
    TypeError,
    AssertionError,
    NotImplementedError,
    TransformationError,
    AdapterClientError,
    StepProcessError,
)


# Stashed on PipelineContext.extras once the run lock exists, so later steps
# can key one row per run without reading the pipeline object.
PIPELINE_RUN_ID_EXTRA = "pipeline_run_id"
PIPELINE_CLEANUPS_EXTRA = "pipeline_cleanups"


def register_pipeline_cleanup(context: PipelineContext, callback: Callable[[], None]) -> None:
    """Run ``callback`` when the pipeline finishes, including after a failed step."""
    cleanups = context.extras.setdefault(PIPELINE_CLEANUPS_EXTRA, [])
    if not isinstance(cleanups, list):
        raise TypeError(f"{PIPELINE_CLEANUPS_EXTRA} must be a list")
    cleanups.append(callback)


def _process_still_needed(
    process: StepProcess, upcoming: list[PipelineStep], *, skipping: bool
) -> bool:
    """True when a step that will still run holds this same child."""
    for step in upcoming:
        if step.process is not process:
            continue
        if skipping and not step.run_if_earlier_step_failed:
            continue
        return True
    return False


@dataclass(frozen=True)
class PipelineContext:
    user_id: str | None = None
    account_id: str | None = None
    progress_window: ProgressWindow | None = None
    loaded_storage_keys: list[str] = field(default_factory=list)
    # Mutable bag for cross-step state (frozen dataclass; mutate the dict, not the field).
    extras: dict[str, Any] = field(default_factory=dict)

    def progress_next(self, message: str) -> None:
        if self.progress_window is not None:
            self.progress_window.next(message)

    def progress_update(self, message: str) -> None:
        if self.progress_window is not None:
            self.progress_window.update(message)

    def progress_pop(self, amount: int = 1) -> None:
        if self.progress_window is not None:
            self.progress_window.pop(amount)

    def progress_success(self, message: str) -> None:
        if self.progress_window is not None:
            self.progress_window.success(message)

    def progress_warning(self, message: str) -> None:
        if self.progress_window is not None:
            self.progress_window.warning(message)

    def progress_error(self, message: str) -> None:
        if self.progress_window is not None:
            self.progress_window.error(message)

    def progress_clear(self) -> None:
        if self.progress_window is not None:
            self.progress_window.clear()


class PipelineStep(ABC):
    """
    Abstract base class for a single pipeline step.

    Subclasses must implement `run()`. Execution (including pre/post
    logic and retry handling) is managed by `execute()`, which is called
    by the Pipeline — not directly by the user.
    """

    def __init__(
        self,
        name: str,
        *,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        critical: bool = True,
        run_if_earlier_step_failed: bool = False,
        no_retry_on: tuple[type[Exception], ...] = _DEFAULT_NO_RETRY_ON,
        logger: EnhancedLogger | None = None,
        process: StepProcess | None = None,
    ) -> None:
        self.name = name
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.critical = critical
        self.run_if_earlier_step_failed = run_if_earlier_step_failed
        self.no_retry_on = no_retry_on
        self.logger = logger or get_logger()
        self.process = process

    @abstractmethod
    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        """Implement the core logic of this step."""

    def execute(self, db_client: DatabaseClient, context: PipelineContext) -> StepResult:
        """
        Run this step with retry handling.
        Called by Pipeline.run() — not directly.
        """
        started_pressure = snapshot_host_pressure()
        self.logger.info(f"[{self.name}] Starting step. {started_pressure.format_fields()}")
        context.progress_next(f"Starting {self.name}...")
        started_at = get_current_datetime()

        attempt = 0
        last_error: Exception | None = None

        while attempt <= self.max_retries:
            if attempt > 0:
                wait = self.backoff_factor**attempt
                self.logger.warning(
                    f"[{self.name}] Retry {attempt}/{self.max_retries} "
                    f"after {wait:.1f}s (reason: {last_error})."
                )
                context.progress_pop()
                context.progress_warning(
                    f"{self.name}: retry {attempt}/{self.max_retries} in {wait:.0f}s..."
                )
                time.sleep(wait)
                context.progress_update(f"Running {self.name}...")

            try:
                self.run(db_client, context)
                finished_at = get_current_datetime()
                duration_s = (finished_at - started_at).total_seconds()
                ended_pressure = snapshot_host_pressure()
                self.logger.info(
                    f"[{self.name}] Completed in {duration_s:.2f}s. "
                    f"delta_rss_mb={ended_pressure.rss_mb - started_pressure.rss_mb:.1f} "
                    f"{ended_pressure.format_fields()}"
                )
                context.progress_pop()
                context.progress_success(f"{self.name} finished ({duration_s:.1f}s).")
                return StepResult(
                    name=self.name,
                    result=PipelineResult.SUCCESS,
                    started_at=started_at,
                    finished_at=finished_at,
                )

            except Exception as e:
                last_error = e
                if isinstance(e, self.no_retry_on):
                    self.logger.error(
                        f"[{self.name}] Non-retryable error: {e}. Aborting step.", exc_info=True
                    )
                    break
                attempt += 1

        # All attempts exhausted (or non-retryable error hit).
        finished_at = get_current_datetime()
        duration_s = (finished_at - started_at).total_seconds()
        ended_pressure = snapshot_host_pressure()
        self.logger.error(
            f"[{self.name}] Failed after {attempt} attempt(s): {last_error}. "
            f"duration_s={duration_s:.2f} {ended_pressure.format_fields()}"
        )
        context.progress_pop()
        context.progress_error(f"{self.name} failed: {last_error}")
        return StepResult(
            name=self.name,
            result=PipelineResult.FAILURE,
            started_at=started_at,
            finished_at=finished_at,
            error_message=str(last_error),
            partial_run=isinstance(last_error, PartialRunError),
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    """
    Orchestrates an ordered sequence of PipelineSteps.

    Lock mechanism (via platform.pipeline_runs):
    - _acquire_lock: inserts a placeholder row with finished_at=EPOCH and
      result=IN_PROGRESS. If a non-stale row already exists for
      (user_id, account_id, name), raises immediately to prevent concurrent runs.
    - _save_run_result: overwrites that placeholder with the real result
      (save_new_to_db merges on run_id as PK), then appends per-step results.
    - Stale lock: a lock is considered abandoned when finished_at=EPOCH and
      started_at is older than `lock_timeout_hours`. Stale locks are silently
      overwritten.
    """

    def __init__(
        self,
        name: str,
        steps: list[PipelineStep],
        user_id: str | None = None,
        account_id: str | None = None,
        db_client: DatabaseClient | None = None,
        storage: ObjectStorage | None = None,
        lock_timeout_hours: float = _DEFAULT_LOCK_TIMEOUT_HOURS,
        logger: EnhancedLogger | None = None,
        progress_window: ProgressWindow | None = None,
    ) -> None:
        self.name = name
        self.context = PipelineContext(
            user_id=user_id, account_id=account_id, progress_window=progress_window
        )
        self.context.progress_clear()  # Clear any previous progress messages
        self.steps = steps
        self.db_client = db_client or get_db_client()
        self._storage = storage
        self.lock_timeout_hours = lock_timeout_hours
        self.logger = logger or get_logger()
        self._run_id: str | None = None

    def run(self) -> PipelineRunResult:
        started_pressure = snapshot_host_pressure()
        self.logger.info(
            f"[Pipeline:{self.name}] Starting for user {self.context.user_id} "
            f"account {self.context.account_id}. {started_pressure.format_fields()}"
        )
        started_at = get_current_datetime()
        step_results: tuple[StepResult, ...] = ()
        pipeline_result = PipelineResult.SUCCESS
        run_result: PipelineRunResult | None = None
        run_error: Exception | None = None
        total_steps = len(self.steps)

        try:
            self.context.progress_next(
                f"Starting {self.name} pipeline ({total_steps} step {'s' if total_steps != 1 else ''})..."
            )
            self._pre_run(started_at)

            skip_until_flagged = False
            for step_index, step in enumerate(self.steps, start=1):
                upcoming = self.steps[step_index:]
                if skip_until_flagged and not step.run_if_earlier_step_failed:
                    self._release_finished_processes(upcoming, skipping=True)
                    continue
                self._ensure_step_process(step)
                self.context.progress_pop()  # pop the previous step result
                self.context.progress_update(
                    f"Running step {step_index}/{total_steps}: {step.name}..."
                )
                step_result = step.execute(self.db_client, self.context)
                step_results += (step_result,)

                # self.context.progress_pop()
                if step_result.result == PipelineResult.FAILURE:
                    if step_result.partial_run:
                        self.logger.warning(
                            f"[Pipeline:{self.name}] Step '{step.name}' did not finish. "
                            "The run is partial. Skipping later steps that do not run after failure."
                        )
                        if pipeline_result != PipelineResult.FAILURE:
                            pipeline_result = PipelineResult.PARTIAL
                        skip_until_flagged = True
                    elif step.critical:
                        self.logger.error(
                            f"[Pipeline:{self.name}] Critical step '{step.name}' failed. "
                            "Skipping later steps that do not run after failure."
                        )
                        # self.context.progress_error(
                        #     f"Pipeline stopped: critical step '{step.name}' failed."
                        # )
                        pipeline_result = PipelineResult.FAILURE
                        skip_until_flagged = True
                    else:
                        self.logger.warning(
                            f"[Pipeline:{self.name}] Non-critical step '{step.name}' "
                            f"failed. Continuing."
                        )
                        # self.context.progress_warning(
                        #     f"Non-critical step '{step.name}' failed; continuing."
                        # )
                        pipeline_result = PipelineResult.PARTIAL
                elif step_result.result == PipelineResult.SUCCESS:
                    # self.context.progress_success(f"Step `{step.name}` successful.")
                    pass
                else:
                    self.logger.log_and_raise(
                        PipelineError(
                            f"Result = {step_result.result.value} for {step.name} (expected SUCCESS or FAILURE)"
                        )
                    )
                self._release_finished_processes(upcoming, skipping=skip_until_flagged)
        except Exception as e:
            if not isinstance(e, PipelineLockError):
                self.context.progress_error("Unknown pipeline error; aborting run.")
            pipeline_result = PipelineResult.FAILURE
            run_error = e

        finally:
            if self._run_id is not None:
                finished_at = get_current_datetime()
                run_result = PipelineRunResult(
                    run_id=self._run_id,
                    name=self.name,
                    user_id=self.context.user_id,
                    account_id=self.context.account_id,
                    result=pipeline_result,
                    started_at=started_at,
                    finished_at=finished_at,
                    step_results=step_results,
                )
                try:
                    self.context.progress_pop()
                    self.context.progress_update(f"Finishing {self.name}...")
                    self._post_run(run_result)
                finally:
                    try:
                        self._run_registered_cleanups()
                    finally:
                        self._release_lock()

        if run_error is not None:
            self.logger.log_and_raise(
                run_error,
                f"[Pipeline:{self.name}] Failed to run: {run_error}",
            )
        elif not run_result:
            self.logger.log_and_raise(
                PipelineError(f"[Pipeline:{self.name}] Run finished without a run_id.")
            )
        else:
            duration_s = run_result.duration_seconds
            ended_pressure = snapshot_host_pressure()
            self.logger.info(
                f"[Pipeline:{self.name}] Finished with result={pipeline_result} "
                f"in {duration_s:.2f}s. "
                f"delta_rss_mb={ended_pressure.rss_mb - started_pressure.rss_mb:.1f} "
                f"{ended_pressure.format_fields()}"
            )
            self.context.progress_pop(2)
            if pipeline_result == PipelineResult.SUCCESS:
                self.context.progress_success(
                    f"Pipeline finished successfully in {duration_s:.1f}s."
                )
            elif pipeline_result == PipelineResult.PARTIAL:
                self.context.progress_warning(
                    f"Pipeline finished with warnings in {duration_s:.1f}s."
                )
            else:
                self.context.progress_error(f"Pipeline failed after {duration_s:.1f}s.")
            return run_result
        assert False  # Should never happen (mypy check)

    # ------------------------------------------------------------------
    # Pre / post hooks
    # ------------------------------------------------------------------

    def _ensure_step_process(self, step: PipelineStep) -> None:
        """Start this step's child on first use and exit it with the pipeline."""
        process = step.process
        if process is None or process.running:
            return
        process.start()
        register_pipeline_cleanup(self.context, process.close)

    def _release_finished_processes(self, upcoming: list[PipelineStep], *, skipping: bool) -> None:
        """Exit a child once no step that will still run carries that same object."""
        seen: list[StepProcess] = []
        for step in self.steps:
            process = step.process
            if process is None or process in seen:
                continue
            seen.append(process)
            if not process.running:
                continue
            if _process_still_needed(process, upcoming, skipping=skipping):
                continue
            process.close()

    def _pre_run(self, started_at: datetime) -> None:
        """Checks and setup before any step runs."""
        self._check_db_connection()
        self.context.progress_pop()
        self._check_storage_connection()
        self.context.progress_pop()
        self._acquire_lock(started_at)
        self.context.progress_pop()

    def _post_run(self, result: PipelineRunResult) -> None:
        """Teardown and persistence — always runs, even on failure."""
        self._save_run_result(result)
        self.context.progress_pop()

    # ------------------------------------------------------------------
    # Lock
    # ------------------------------------------------------------------

    def _acquire_lock(self, started_at: datetime) -> None:
        """
        Register this run as active by inserting a placeholder row with
        finished_at=EPOCH. Raises if a non-stale lock exists for
        (user_id, account_id, name). Sets self._run_id on success.
        """
        meta = PipelineRunResult.get_metadata()
        self.db_client.ensure_metadata(meta)

        self.context.progress_next("Registering pipeline run for current account...")

        name_clause = generate_ident_is_literal("name", self.name)
        user_id_clause = generate_ident_is_literal("user_id", self.context.user_id)
        account_id_clause = generate_ident_is_literal("account_id", self.context.account_id)
        finished_at_clause = generate_ident_is_literal("finished_at", _LOCK_EPOCH.isoformat())
        active_lock_where = (
            f"{name_clause} AND {user_id_clause} AND {account_id_clause} AND {finished_at_clause}"
        )
        existing: list[dict] = self.db_client.read(  # type: ignore[assignment]
            meta,
            columns=["run_id", "started_at"],
            where=active_lock_where,
        )

        if existing:
            stale_cutoff = as_utc(get_current_datetime()) - timedelta(hours=self.lock_timeout_hours)
            fresh_locks = [lock for lock in existing if as_utc(lock["started_at"]) > stale_cutoff]

            if fresh_locks:
                locked_at = as_utc(fresh_locks[0]["started_at"])
                self.context.progress_pop()
                self.context.progress_error("Found an existing unfinished pipeline run; aborting.")
                self.logger.log_and_raise(
                    PipelineLockError(
                        f"[Pipeline:{self.name}] Already running for user "
                        f"{self.context.user_id!r} account {self.context.account_id!r} "
                        f"(started at {locked_at}). Aborting."
                    )
                )

            self.logger.warning(
                f"[Pipeline:{self.name}] Stale lock found "
                f"({len(existing)} active lock row(s)). Removing before acquiring a new lock."
            )
            self.db_client.delete_where(meta, where=active_lock_where)

        run_id = str(uuid4())
        PipelineRunResult(
            run_id=run_id,
            name=self.name,
            user_id=self.context.user_id,
            account_id=self.context.account_id,
            result=PipelineResult.IN_PROGRESS,  # placeholder — overwritten in _save_run_result
            started_at=started_at,
            finished_at=_LOCK_EPOCH,
        ).save_new_to_db(self.db_client)

        self._run_id = run_id
        self.context.extras[PIPELINE_RUN_ID_EXTRA] = run_id
        self.logger.info(f"[Pipeline:{self.name}] Lock acquired (run_id={run_id}).")
        self.context.progress_pop()
        self.context.progress_success("Succesfully registered current pipeline run.")

    def _run_registered_cleanups(self) -> None:
        """Run callbacks registered during the run. One failure does not skip the rest."""
        cleanups = self.context.extras.get(PIPELINE_CLEANUPS_EXTRA) or []
        if not isinstance(cleanups, list):
            return
        for cleanup in cleanups:
            try:
                cleanup()
            except Exception:
                self.logger.exception("[Pipeline:%s] Cleanup failed.", self.name)

    def _release_lock(self) -> bool:
        """
        Remove this run's active lock row if it still exists.

        The normal post-run path overwrites the lock row with the final run
        result. This cleanup only deletes rows that are still marked active.
        Returns True if cleanup completed without error, otherwise False.
        """
        if self._run_id is None:
            return True

        meta = PipelineRunResult.get_metadata()
        run_id_clause = generate_ident_is_literal("run_id", self._run_id)
        finished_at_clause = generate_ident_is_literal("finished_at", _LOCK_EPOCH.isoformat())
        active_lock_where = f"{run_id_clause} AND {finished_at_clause}"

        try:
            deleted = self.db_client.delete_where(meta, where=active_lock_where)
        except Exception as e:
            self.logger.error(
                f"[Pipeline:{self.name}] Failed to release active lock "
                f"(run_id={self._run_id}): {e}",
                exc_info=True,
            )
            return False

        if deleted:
            self.logger.warning(
                f"[Pipeline:{self.name}] Released dangling active lock (run_id={self._run_id})."
            )
        return True

    # ------------------------------------------------------------------
    # DB helpers
    # ------------------------------------------------------------------

    def _check_db_connection(self) -> None:
        """Verify DB is reachable before starting."""
        self.context.progress_next("Checking database connection...")
        try:
            self.db_client.engine.connect()
            self.logger.info(f"[Pipeline:{self.name}] DB connection OK.")
            self.context.progress_pop()
            self.context.progress_success("Database connection OK.")
        except Exception as e:
            self.logger.log_and_raise(
                DatabaseError(f"[Pipeline:{self.name}] DB unreachable before run: {e}")
            )

    def _check_storage_connection(self) -> None:
        """Verify raw object storage is reachable before starting."""
        self.context.progress_next("Checking raw storage connection...")
        try:
            check_raw_storage_health(
                self._storage if self._storage is not None else get_raw_storage()
            )
            self.logger.info(f"[Pipeline:{self.name}] Raw storage connection OK.")
            self.context.progress_pop()
            self.context.progress_success("Raw storage connection OK.")
        except Exception as e:
            self.logger.log_and_raise(
                FileError(f"[Pipeline:{self.name}] Raw storage unreachable before run: {e}")
            )

    def _save_run_result(self, result: PipelineRunResult) -> None:
        """
        Overwrite the placeholder lock row with the real result (merge on
        run_id as PK), then append per-step results. Always called — even
        on failure.
        """
        try:
            self.context.progress_next("Saving pipeline run result to database...")
            result.save_to_db(self.db_client)

            for step_order, step_result in enumerate(result.step_results):
                PipelineRunStepResult.from_step_result(
                    run_id=result.run_id,
                    step_order=step_order,
                    step_result=step_result,
                ).save_to_db(self.db_client)

            self.logger.info(f"[Pipeline:{self.name}] Run result saved (run_id={result.run_id}).")
            self.context.progress_pop()
            self.context.progress_success("Pipeline run result saved to database.")
        except Exception as e:
            self.logger.log_and_raise(
                DatabaseError(f"[Pipeline:{self.name}] Failed to save run result: {e}.")
            )
