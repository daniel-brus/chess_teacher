import multiprocessing
from queue import Empty

from chess_teacher.bots.strength_catchup import (
    PLATFORM_STRENGTH_LIMIT,
    run_strength_catchup,
)
from chess_teacher.maintenance.pipeline_steps import (
    AggregateExceptionHourlyStep,
    AggregateLogLevelHourlyStep,
    ClearOrphanedPipelineRunLocksStep,
    DeleteOldRawLogsStep,
    DeleteOldS3LogFilesStep,
    DeleteOldWarningErrorLogsStep,
    InvalidateAdminLogDashboardCacheStep,
    LoadRawLogsStep,
    PromoteWarningErrorLogsStep,
)
from chess_teacher.pipelines.neural_network.training.main import run_baseline_training_pipeline
from chess_teacher.pipelines.neural_network.training.schemes import ModelTraining
from chess_teacher.utils.db.client import get_db_client
from chess_teacher.utils.env_utils import get_optional_env_variable
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_base import Pipeline
from chess_teacher.utils.pipeline_utils.pipeline_helpers import (
    PipelineResult,
    PipelineRunResult,
)

logger = get_logger()

BASELINE_NIGHTLY_ROUNDS_ENV = "BASELINE_NIGHTLY_ROUNDS"


def resolve_baseline_nightly_rounds(raw: str | None = None) -> int:
    """How many baseline train-and-promote rounds the nightly job may run.

    Empty or invalid values stay at 1. A later round runs only when enough
    unprocessed registry-train moves remain after the previous round.
    """
    text = raw if raw is not None else get_optional_env_variable(BASELINE_NIGHTLY_ROUNDS_ENV)
    text = text.strip()
    if not text:
        return 1
    try:
        value = int(text)
    except ValueError:
        logger.warning("%s=%r is not an integer; using 1.", BASELINE_NIGHTLY_ROUNDS_ENV, text)
        return 1
    if value < 1:
        logger.warning("%s=%s is below 1; using 1.", BASELINE_NIGHTLY_ROUNDS_ENV, value)
        return 1
    return value


def run_maintenance() -> PipelineRunResult:
    """Log cleanup and orphan-lock maintenance. Does not train."""
    return Pipeline(
        name="maintenance",
        steps=[
            LoadRawLogsStep(),
            PromoteWarningErrorLogsStep(),
            AggregateLogLevelHourlyStep(),
            AggregateExceptionHourlyStep(),
            InvalidateAdminLogDashboardCacheStep(),
            DeleteOldRawLogsStep(),
            DeleteOldWarningErrorLogsStep(),
            DeleteOldS3LogFilesStep(),
            ClearOrphanedPipelineRunLocksStep(),
        ],
    ).run()


def run_nightly_baseline_rounds(rounds: int) -> tuple[PipelineRunResult, ...]:
    """Run up to ``rounds`` platform train-and-promote passes.

    The first pass always runs, including when it will skip for lack of data.
    Later passes run only while unprocessed registry-train moves stay at or
    above the training minimum. A failed pass stops the loop.
    """
    rounds = max(1, int(rounds))
    results: list[PipelineRunResult] = []
    scheme: ModelTraining | None = None
    db_client = None
    for index in range(rounds):
        if index > 0:
            # Open Postgres only when a later round needs the pending-move count.
            # Round 1 always delegates to the pipeline, which has its own client.
            if scheme is None or db_client is None:
                scheme = ModelTraining()
                db_client = get_db_client()
            pending = scheme.count_pending(db_client)
            if pending < scheme.min_new_moves:
                logger.info(
                    "Nightly baseline stopping after %s round(s): pending=%s < min=%s",
                    index,
                    pending,
                    scheme.min_new_moves,
                )
                break
        logger.info("Nightly baseline round %s/%s", index + 1, rounds)
        result = run_baseline_training_pipeline(promote=True)
        results.append(result)
        if result.result in {PipelineResult.FAILURE, PipelineResult.PARTIAL}:
            logger.warning(
                "Nightly baseline round %s/%s stopped the loop result=%s",
                index + 1,
                rounds,
                result.result.value,
            )
            break
    return tuple(results)


def _maintenance_child_main(result_queue: multiprocessing.Queue) -> None:
    """Run maintenance in this process and hand the result back to the parent."""
    try:
        result_queue.put(("ok", run_maintenance()))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _new_maintenance_process(
    ctx: object,
    result_queue: multiprocessing.Queue,
) -> multiprocessing.Process:
    # Spawn context exposes Process; the stubs type that context as BaseContext
    # without the constructor attribute.
    start_process = getattr(ctx, "Process")
    return start_process(target=_maintenance_child_main, args=(result_queue,))


def run_maintenance_in_child() -> PipelineRunResult:
    """Run :func:`run_maintenance` in a spawned child and wait until it exits.

    The child exit is what returns the ingest allocator to the host before
    baseline training starts in the parent.
    """
    ctx = multiprocessing.get_context("spawn")
    result_queue: multiprocessing.Queue = ctx.Queue()
    process = _new_maintenance_process(ctx, result_queue)
    process.start()
    process.join()
    try:
        if process.exitcode != 0:
            raise RuntimeError(
                f"Maintenance child exited with code {process.exitcode} before returning a result."
            )
        try:
            # get_nowait races the queue feeder thread: put() can return before
            # the object is visible, which showed up as an empty queue on Linux CI.
            status, payload = result_queue.get(timeout=30)
        except Empty:
            raise RuntimeError("Maintenance child exited without a result.") from None
        if status != "ok":
            raise RuntimeError(f"Maintenance child failed: {payload}")
        return payload
    finally:
        result_queue.close()
        result_queue.join_thread()


def run_nightly_maintenance(
    *,
    baseline_rounds: int = 1,
) -> tuple[PipelineRunResult, tuple[PipelineRunResult, ...]]:
    """Nightly job: maintenance in a child, then baseline rounds and strength catch-up."""
    maintenance = run_maintenance_in_child()
    training = run_nightly_baseline_rounds(baseline_rounds)
    run_strength_catchup(user_id=None, limit=PLATFORM_STRENGTH_LIMIT)
    return maintenance, training
