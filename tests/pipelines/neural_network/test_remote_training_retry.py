"""Direct laptop transfers retry a dropped connection, and no more than that."""

from __future__ import annotations

from typing import Any

import pytest

from chess_teacher.pipelines.neural_network.worker.remote_training import _run_direct
from chess_teacher.utils.engine_worker.errors import (
    EngineWorkerRejectedError,
    EngineWorkerUnreachableError,
)


class _Client:
    def __init__(self) -> None:
        self.puts = 0
        self.starts = 0
        self.models = 0
        self.state = "waiting_inputs"

    def submit(
        self, op: str, payload: dict[str, Any], *, idempotency_key: str | None = None
    ) -> dict:
        del op, payload, idempotency_key
        return {"job_id": "job-1", "state": self.state}

    def put_input(self, job_id: str, name: str, data: bytes) -> None:
        del job_id, name, data
        self.puts += 1
        if self.puts == 1:
            raise EngineWorkerUnreachableError("timed out")

    def start(self, job_id: str) -> None:
        del job_id
        self.starts += 1
        if self.starts == 1:
            self.state = "running"
            raise EngineWorkerUnreachableError("timed out")

    def job(self, job_id: str, *, after: int = 0) -> dict[str, Any]:
        del job_id, after
        return {"state": self.state}

    def wait(self, job_id: str, *, deadline_s: float) -> dict[str, Any]:
        del job_id, deadline_s
        return {"metrics": {"n": 1}}

    def model_bytes(self, job_id: str) -> bytes:
        del job_id
        self.models += 1
        if self.models == 1:
            raise EngineWorkerUnreachableError("timed out")
        return b"keras"


def test_direct_transfer_retries_a_dropped_upload_start_and_model_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "chess_teacher.pipelines.neural_network.worker.remote_training.time.sleep",
        lambda _s: None,
    )
    client = _Client()
    result, model = _run_direct(
        client,  # type: ignore[arg-type]
        "fit",
        {"batch_contract": 1},
        {"batch": b"rows"},
        idempotency_key="run:fit",
        want_model=True,
    )
    assert result == {"metrics": {"n": 1}}
    assert model == b"keras"
    assert client.puts == 2
    assert client.starts == 2
    assert client.models == 2


def test_lost_start_reply_continues_when_the_job_already_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "chess_teacher.pipelines.neural_network.worker.remote_training.time.sleep",
        lambda _s: None,
    )
    client = _Client()
    client.put_input = lambda *_args: None  # type: ignore[method-assign]

    def lost_start(job_id: str) -> None:
        del job_id
        client.starts += 1
        client.state = "running"
        raise EngineWorkerUnreachableError("timed out")

    client.start = lost_start  # type: ignore[method-assign]
    result, model = _run_direct(
        client,  # type: ignore[arg-type]
        "fit",
        {},
        {"batch": b"rows"},
        idempotency_key="run:fit",
        want_model=True,
    )
    assert result == {"metrics": {"n": 1}}
    assert model == b"keras"
    assert client.starts == 3


def test_direct_transfer_does_not_retry_a_rejected_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "chess_teacher.pipelines.neural_network.worker.remote_training.time.sleep",
        lambda _s: None,
    )
    client = _Client()

    def reject(job_id: str, name: str, data: bytes) -> None:
        del job_id, name, data
        client.puts += 1
        raise EngineWorkerRejectedError("body too large")

    client.put_input = reject  # type: ignore[method-assign]
    with pytest.raises(Exception, match="body too large"):
        _run_direct(
            client,  # type: ignore[arg-type]
            "fit",
            {},
            {"batch": b"rows"},
            idempotency_key="run:fit",
            want_model=False,
        )
    assert client.puts == 1
