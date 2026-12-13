"""Errors the engine-worker client raises. Call sites decide fallback vs partial."""

from __future__ import annotations


class EngineWorkerError(RuntimeError):
    """The remote engine worker did not complete the call."""


class EngineWorkerUnreachableError(EngineWorkerError):
    """No answer: connection failed, timed out, or the job disappeared."""


class EngineWorkerBusyError(EngineWorkerError):
    """The play lane already holds a model."""


class EngineWorkerRejectedError(EngineWorkerError):
    """The worker answered with a failure. Do not fall back."""


class EngineBuildMismatchError(EngineWorkerError):
    """The laptop image is not the image this process was built from."""
