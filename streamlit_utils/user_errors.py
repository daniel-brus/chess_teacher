"""Turn app exceptions into short on-screen messages.

The full traceback stays in the server log. The page shows a title, a sentence,
and a retry button when trying again can help.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from chess_teacher.utils.engine_worker.errors import (
    EngineBuildMismatchError,
    EngineWorkerBusyError,
    EngineWorkerRejectedError,
    EngineWorkerUnreachableError,
)
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.step_process import StepProcessError

logger = get_logger()

_PLAY_WORKER_EXITED = "play worker exited"
_ENGINE_OFFLINE = "neural engine is offline"
_ENGINE_BUSY = "engine is busy"


@dataclass(frozen=True)
class UserFacingError:
    """What the page should show for one failure."""

    title: str
    detail: str
    retryable: bool


def describe_user_error(exc: BaseException) -> UserFacingError:
    """Map an exception to a short message. Walk causes so wrapped errors still match."""
    for current in _exception_chain(exc):
        mapped = _describe_one(current)
        if mapped is not None:
            return mapped
    return UserFacingError(
        title="Something went wrong",
        detail="The page could not finish that action. Try again. If it keeps happening, come back later.",
        retryable=True,
    )


def render_user_error(exc: BaseException, *, retry_key: str) -> None:
    """Log the failure and show the short message. Never render the traceback."""
    message = describe_user_error(exc)
    logger.error("Showing user-facing error title=%s", message.title, exc_info=exc)
    st.error(message.title)
    st.write(message.detail)
    if message.retryable and st.button("Try again", key=retry_key):
        st.rerun()


def is_retryable_error(exc: BaseException) -> bool:
    return describe_user_error(exc).retryable


def _describe_one(exc: BaseException) -> UserFacingError | None:
    text = str(exc).lower()
    if isinstance(exc, EngineBuildMismatchError):
        return UserFacingError(
            title="The chess engine needs an update",
            detail="The laptop engine is on a different version from the app. Update the laptop, then try again.",
            retryable=False,
        )
    if isinstance(exc, EngineWorkerBusyError) or _ENGINE_BUSY in text:
        return UserFacingError(
            title="The chess engine is busy",
            detail="Another game is using the opponent right now. Wait a moment, then try again.",
            retryable=True,
        )
    if isinstance(exc, EngineWorkerUnreachableError) or _ENGINE_OFFLINE in text:
        return UserFacingError(
            title="The chess engine is offline",
            detail="The app could not reach the laptop engine. Check that it is running, then try again.",
            retryable=True,
        )
    if isinstance(exc, EngineWorkerRejectedError) or isinstance(exc, StepProcessError):
        if _PLAY_WORKER_EXITED in text:
            return UserFacingError(
                title="The opponent stopped",
                detail="The chess engine exited while preparing the opponent. Try again.",
                retryable=True,
            )
        return UserFacingError(
            title="The opponent could not start",
            detail="The chess engine refused that request. Try again in a moment.",
            retryable=True,
        )
    return None


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return chain
