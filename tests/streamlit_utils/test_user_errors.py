from __future__ import annotations

from chess_teacher.utils.engine_worker.errors import (
    EngineBuildMismatchError,
    EngineWorkerBusyError,
    EngineWorkerRejectedError,
    EngineWorkerUnreachableError,
)
from chess_teacher.utils.pipeline_utils.step_process import StepProcessError
from streamlit_utils.user_errors import describe_user_error


def test_play_worker_exited_asks_to_retry() -> None:
    message = describe_user_error(
        EngineWorkerRejectedError('{"error": "RuntimeError: play worker exited"}')
    )
    assert message.title == "The opponent stopped"
    assert message.retryable is True
    assert "Traceback" not in message.detail


def test_wrapped_offline_error_uses_the_cause() -> None:
    wrapped = StepProcessError(
        "The neural engine is offline. This game cannot switch to another opponent."
    )
    wrapped.__cause__ = EngineWorkerUnreachableError("HTTP 502")
    message = describe_user_error(wrapped)
    assert message.title == "The chess engine is offline"
    assert message.retryable is True


def test_busy_and_mismatch_messages() -> None:
    busy = describe_user_error(EngineWorkerBusyError("engine is busy"))
    mismatch = describe_user_error(EngineBuildMismatchError("engine worker build_id='0.19.8'"))
    assert busy.retryable is True
    assert mismatch.retryable is False
    assert "update" in mismatch.detail.lower()


def test_unknown_error_hides_internal_text() -> None:
    message = describe_user_error(RuntimeError("secret stack detail"))
    assert message.title == "Something went wrong"
    assert "secret stack detail" not in message.detail
    assert "secret stack detail" not in message.title
