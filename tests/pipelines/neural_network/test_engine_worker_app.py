"""Lane admission and the HTTP job table. No TensorFlow and no Stockfish."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer

from chess_teacher.pipelines.neural_network.worker.engine_worker_app import EngineWorkerApp
from chess_teacher.pipelines.neural_network.worker.engine_worker_lanes import admit
from chess_teacher.utils.engine_worker.client import EngineWorkerClient
from chess_teacher.utils.engine_worker.errors import EngineWorkerBusyError


def test_admit_queues_a_second_train_and_busies_a_second_play() -> None:
    assert admit("fit", running=0) == "start"
    assert admit("fit", running=1) == "queue"
    assert admit("load_model", running=0) == "start"
    assert admit("load_model", running=1) == "busy"
    assert admit("evaluate_positions", running=1) == "queue"


def test_direct_inputs_wait_until_start_and_return_the_model() -> None:
    seen: dict[str, object] = {}

    def train(op: str, payload: dict) -> dict:
        seen["op"] = op
        seen["batch"] = payload["_inputs"]["batch"]
        return {"metrics": {"n": 1}, "model_bytes": b"keras"}

    app = EngineWorkerApp("secret", {"train": train})
    raw = json.dumps({
        "op": "fit",
        "payload": {"direct_inputs": True, "batch_contract": 1},
    }).encode()
    status, body = app.handle("POST", "/jobs", {"Authorization": "Bearer secret"}, raw)
    assert status == 202
    assert body["state"] == "waiting_inputs"
    job_id = body["job_id"]
    status, _ = app.handle(
        "POST",
        f"/jobs/{job_id}/inputs/batch",
        {"Authorization": "Bearer secret"},
        b"batch-bytes",
    )
    assert status == 200
    status, started = app.handle(
        "POST",
        f"/jobs/{job_id}/start",
        {"Authorization": "Bearer secret"},
        b"",
    )
    assert status == 202
    assert _wait_done(app, job_id)
    assert seen["batch"] == b"batch-bytes"
    model_status, model = app.model_bytes(job_id)
    assert model_status == 200
    assert model == b"keras"
    assert app._jobs[job_id].inputs == {}
    del started


def test_finished_jobs_are_removed_after_the_keep_window() -> None:
    app = EngineWorkerApp(
        "secret",
        {"evaluate": lambda _op, _payload: {"ok": True}},
        job_keep_s=30,
    )
    job = _submit(app, "evaluate_positions", {"name": "done"})
    assert _wait_done(app, job["job_id"])
    app._job_keep_s = 0
    status, body = app.handle(
        "GET",
        f"/jobs/{job['job_id']}",
        {"Authorization": "Bearer secret"},
        b"",
    )
    assert status == 404
    assert "unknown job" in body["error"]


def test_health_requires_the_token_and_reports_the_build() -> None:
    app = EngineWorkerApp("secret", {})
    status, _ = app.handle("GET", "/health", {}, b"")
    assert status == 401
    status, body = app.handle("GET", "/health", {"Authorization": "Bearer secret"}, b"")
    assert status == 200
    assert body["build_id"]
    assert body["lanes"]["play"] == 0
    assert body["contracts"]["batch"] == [1]
    assert body["direct_inputs"] is True


def test_second_play_load_is_busy() -> None:
    app = EngineWorkerApp("secret", {"play": lambda _op, _payload: {"name": "Bot"}})
    first, _ = _play(app, "load_model")
    second, body = _play(app, "load_model")
    assert first == 200
    assert second == 409
    assert "busy" in body["error"]


def test_evaluate_jobs_run_one_at_a_time() -> None:
    started = threading.Event()
    release = threading.Event()
    seen: list[str] = []

    def evaluate(_op: str, payload: dict) -> dict:
        seen.append(payload["name"])
        if payload["name"] == "first":
            started.set()
            assert release.wait(2)
        return {"results": []}

    app = EngineWorkerApp("secret", {"evaluate": evaluate})
    first = _submit(app, "evaluate_positions", {"name": "first"})
    assert started.wait(2)
    second = _submit(app, "evaluate_positions", {"name": "second"})
    queued, queued_body = app.handle(
        "GET",
        f"/jobs/{second['job_id']}",
        {"Authorization": "Bearer secret"},
        b"",
    )
    assert queued == 200
    assert queued_body["state"] == "queued"
    release.set()
    assert _wait_done(app, first["job_id"])
    assert _wait_done(app, second["job_id"])
    assert seen == ["first", "second"]


def test_poll_returns_each_log_line_once() -> None:
    from chess_teacher.pipelines.neural_network.worker.engine_worker_app import (
        logger as engine_logger,
    )

    def evaluate(_op: str, payload: dict) -> dict:
        engine_logger.info("remote batch %s", payload["name"])
        return {"results": []}

    app = EngineWorkerApp("secret", {"evaluate": evaluate})
    job = _submit(app, "evaluate_positions", {"name": "first"})
    assert _wait_done(app, job["job_id"])
    status, body = app.handle(
        "GET",
        f"/jobs/{job['job_id']}",
        {"Authorization": "Bearer secret"},
        b"",
    )
    assert status == 200
    assert any(line == "remote batch first" for line in body["logs"])
    status, again = app.handle(
        "GET",
        f"/jobs/{job['job_id']}?after={body['log_next']}",
        {"Authorization": "Bearer secret"},
        b"",
    )
    assert status == 200
    assert again["logs"] == []


def test_log_buffer_reports_a_gap_when_lines_were_dropped() -> None:
    from chess_teacher.pipelines.neural_network.worker.engine_worker_app import Job

    job = Job(job_id="1", op="fit", lane="train", payload={})
    for index in range(2001):
        job.add_log(f"line {index}")
    logs, nxt = job.logs_after(0)
    assert nxt == 2001
    assert logs[0].startswith("... skipped ")
    assert logs[-1] == "line 2000"


def test_client_sees_busy_from_a_live_server() -> None:
    app = EngineWorkerApp("secret", {"play": lambda _op, _payload: {"name": "Bot"}})
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    client = EngineWorkerClient(f"http://127.0.0.1:{port}", "secret", sleep=lambda _s: None)
    try:
        assert client.load_model({}).get("name") == "Bot"
        try:
            client.load_model({})
        except EngineWorkerBusyError:
            return
        raise AssertionError("second load should be busy")
    finally:
        server.shutdown()


def _play(app: EngineWorkerApp, op: str) -> tuple[int, dict]:
    raw = json.dumps({"op": op, "payload": {}}).encode()
    return app.handle("POST", "/play", {"Authorization": "Bearer secret"}, raw)


def _submit(app: EngineWorkerApp, op: str, payload: dict) -> dict:
    raw = json.dumps({"op": op, "payload": payload}).encode()
    status, body = app.handle("POST", "/jobs", {"Authorization": "Bearer secret"}, raw)
    assert status == 202
    return body


def _wait_done(app: EngineWorkerApp, job_id: str) -> bool:
    for _ in range(50):
        _status, body = app.handle(
            "GET",
            f"/jobs/{job_id}",
            {"Authorization": "Bearer secret"},
            b"",
        )
        if body["state"] in {"succeeded", "failed"}:
            assert body["state"] == "succeeded"
            return True
        threading.Event().wait(0.02)
    raise AssertionError(f"job {job_id} did not finish")


def _handler(app: EngineWorkerApp):
    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._go("GET")

        def do_POST(self) -> None:
            self._go("POST")

        def _go(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length else b""
            status, payload = app.handle(method, self.path, dict(self.headers), body)
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    return Handler


def test_bulk_evaluation_does_not_block_regular_evaluation() -> None:
    started = threading.Event()
    release = threading.Event()

    def bulk(_op: str, _payload: dict) -> dict:
        started.set()
        assert release.wait(5)
        return {"results": ["bulk"]}

    app = EngineWorkerApp(
        "secret",
        {"evaluate": lambda _op, _payload: {"results": ["regular"]}, "evaluate_bulk": bulk},
    )
    first = _submit(app, "evaluate_positions", {"bulk": True})
    assert started.wait(2)
    second = _submit(app, "evaluate_positions", {})
    assert _wait_done(app, second["job_id"])
    assert app._jobs[second["job_id"]].result == {"results": ["regular"]}
    release.set()
    assert _wait_done(app, first["job_id"])
    assert app._jobs[first["job_id"]].result == {"results": ["bulk"]}
