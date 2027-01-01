"""Job polls survive a brief laptop stall instead of aborting the wait."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from chess_teacher.utils.engine_worker.client import (
    HEALTH_TIMEOUT_S,
    POLL_TIMEOUT_RETRIES,
    POLL_TIMEOUT_S,
    EngineWorkerClient,
)
from chess_teacher.utils.engine_worker.errors import EngineWorkerUnreachableError


def test_job_poll_uses_the_longer_poll_timeout() -> None:
    seen: list[float] = []
    client = EngineWorkerClient("http://laptop.example", "secret")

    def capture(method: str, path: str, **kwargs: Any) -> dict[str, str]:
        seen.append(float(kwargs["timeout"]))
        if path == "/health":
            return {"build_id": "test"}
        return {"job_id": "job-1", "state": "running"}

    client._request = capture  # type: ignore[method-assign]
    client.health()
    client.job("job-1")
    assert seen == [HEALTH_TIMEOUT_S, POLL_TIMEOUT_S]


def test_health_logs_the_laptop_build(caplog: pytest.LogCaptureFixture) -> None:
    client = EngineWorkerClient("http://laptop.example", "secret")

    def capture(method: str, path: str, **kwargs: Any) -> dict[str, object]:
        del method, kwargs
        assert path == "/health"
        return {"build_id": "0.19.9", "direct_inputs": True}

    client._request = capture  # type: ignore[method-assign]
    with caplog.at_level("INFO"):
        body = client.health()
    assert body["build_id"] == "0.19.9"
    assert "Engine worker health build_id=0.19.9 direct_inputs=True" in caplog.text


@pytest.mark.parametrize(
    ("op", "interval"),
    [("evaluate_positions", 5.0), ("strength_match", 15.0)],
)
def test_run_polls_eval_jobs_faster(op: str, interval: float) -> None:
    sleeps: list[float] = []
    client = EngineWorkerClient("http://laptop.example", "secret", sleep=sleeps.append)
    replies = iter([
        {"job_id": "job-1"},
        {"state": "running"},
        {"state": "succeeded", "result": {"ok": True}},
    ])
    client._request = lambda *_a, **_k: next(replies)  # type: ignore[method-assign]
    assert client.run(op, {}) == {"ok": True}
    assert sleeps == [interval]


def test_wait_retries_a_transient_poll_timeout() -> None:
    client = EngineWorkerClient(
        "http://laptop.example",
        "secret",
        sleep=lambda _s: None,
        monotonic=_clock(),
    )
    calls = {"n": 0}

    def flaky_job(job_id: str, *, after: int = 0) -> dict[str, Any]:
        del job_id, after
        calls["n"] += 1
        if calls["n"] == 1:
            raise EngineWorkerUnreachableError("timed out")
        return {"state": "succeeded", "result": {"ok": True}, "logs": [], "log_next": 0}

    client.job = flaky_job  # type: ignore[method-assign]
    assert client.wait("job-1", deadline_s=60) == {"ok": True}
    assert calls["n"] == 2


def test_wait_does_not_retry_a_missing_job() -> None:
    client = EngineWorkerClient(
        "http://laptop.example",
        "secret",
        sleep=lambda _s: None,
        monotonic=_clock(),
    )
    calls = {"n": 0}

    def missing(job_id: str, *, after: int = 0) -> dict[str, Any]:
        del after
        calls["n"] += 1
        raise EngineWorkerUnreachableError(f'{{"error": "unknown job {job_id}"}}')

    client.job = missing  # type: ignore[method-assign]
    with pytest.raises(EngineWorkerUnreachableError, match="unknown job"):
        client.wait("job-1", deadline_s=60)
    assert calls["n"] == 1


def test_wait_survives_a_poll_slower_than_the_health_timeout() -> None:
    """A 4 s job poll used to exceed HEALTH_TIMEOUT_S and abort a healthy wait."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowJobHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    client = EngineWorkerClient(
        f"http://127.0.0.1:{port}",
        "secret",
        sleep=lambda _s: None,
    )
    try:
        assert client.wait("job-1", deadline_s=20) == {"ok": True}
    finally:
        server.shutdown()


def test_wait_timeout_retry_budget_is_bounded() -> None:
    client = EngineWorkerClient(
        "http://laptop.example",
        "secret",
        sleep=lambda _s: None,
        monotonic=_clock(),
    )
    calls = {"n": 0}

    def always_timeout(job_id: str, *, after: int = 0) -> dict[str, Any]:
        del job_id, after
        calls["n"] += 1
        raise EngineWorkerUnreachableError("<urlopen error timed out>")

    client.job = always_timeout  # type: ignore[method-assign]
    with pytest.raises(EngineWorkerUnreachableError, match="timed out"):
        client.wait("job-1", deadline_s=60)
    assert calls["n"] == POLL_TIMEOUT_RETRIES + 1


class _SlowJobHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        time.sleep(HEALTH_TIMEOUT_S + 1.0)
        raw = json.dumps({
            "job_id": "job-1",
            "state": "succeeded",
            "result": {"ok": True},
            "logs": [],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args


def _clock() -> Any:
    now = {"t": 0.0}

    def monotonic() -> float:
        now["t"] += 0.01
        return now["t"]

    return monotonic
