"""Per-job log sink for the engine worker drain thread.

The HTTP poll reads lines the drain thread and its child stderr writer append.
A context variable keeps that sink off other threads, which do not own the job.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable

EngineLogSink = Callable[[str], None]

engine_log_sink: contextvars.ContextVar[EngineLogSink | None] = contextvars.ContextVar(
    "engine_log_sink",
    default=None,
)
