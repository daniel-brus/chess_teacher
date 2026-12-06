"""Remote engine worker client. Empty URL keeps local subprocesses."""

from chess_teacher.utils.engine_worker.client import (
    engine_worker_enabled,
    engine_worker_url,
)
from chess_teacher.utils.engine_worker.errors import (
    EngineBuildMismatchError,
    EngineWorkerBusyError,
    EngineWorkerError,
    EngineWorkerRejectedError,
    EngineWorkerUnreachableError,
)

__all__ = [
    "EngineBuildMismatchError",
    "EngineWorkerBusyError",
    "EngineWorkerError",
    "EngineWorkerRejectedError",
    "EngineWorkerUnreachableError",
    "engine_worker_enabled",
    "engine_worker_url",
]
