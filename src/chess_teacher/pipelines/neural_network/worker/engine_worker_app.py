"""HTTP front for the laptop engine worker.

The process loads neither TensorFlow nor a long-lived engine. Each lane's work
runs in a child started by module name. Tests pass ``runners`` and never spawn.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from chess_teacher.pipelines.neural_network.worker.engine_contract import advertised_contracts
from chess_teacher.pipelines.neural_network.worker.engine_worker_lanes import admit, lane_for
from chess_teacher.pipelines.neural_network.worker.engine_worker_log import engine_log_sink
from chess_teacher.utils.engine_worker.client import build_id
from chess_teacher.utils.env_utils import get_optional_env_variable
from chess_teacher.utils.logging import get_logger

logger = get_logger()

PLAY_IDLE_S = 30 * 60
JOB_KEEP_S = 30 * 60
_MAX_BODY = 2_000_000
_MAX_INPUT = 256_000_000
_INPUT_NAMES = frozenset({"batch", "parent", "model", "weights"})
_LOG_KEEP = 2000
_LOG_LINE = 500

Runner = Callable[[str, dict[str, Any]], Any]


@dataclass
class Job:
    job_id: str
    op: str
    lane: str
    payload: dict[str, Any]
    state: str = "queued"
    inputs: dict[str, bytes] = field(default_factory=dict)
    model_bytes: bytes | None = None
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.monotonic)
    finished: float | None = None
    log_lines: deque[tuple[int, str]] = field(default_factory=deque)
    log_seq: int = 0

    def add_log(self, line: str) -> None:
        text = line.strip().replace("\x00", "")
        if not text:
            return
        if len(text) > _LOG_LINE:
            text = text[:_LOG_LINE]
        self.log_seq += 1
        self.log_lines.append((self.log_seq, text))
        while len(self.log_lines) > _LOG_KEEP:
            self.log_lines.popleft()

    def logs_after(self, after: int) -> tuple[list[str], int]:
        lines: list[str] = []
        noted_gap = False
        for seq, text in self.log_lines:
            if seq <= after:
                continue
            if not noted_gap and seq > after + 1:
                lines.append(f"... skipped {seq - after - 1} engine log lines")
                noted_gap = True
            lines.append(text)
        return lines, self.log_seq


class EngineWorkerApp:
    """Token-checked job table. One worker thread per queue lane."""

    def __init__(
        self,
        token: str,
        runners: dict[str, Runner],
        *,
        idle_s: float = PLAY_IDLE_S,
        job_keep_s: float = JOB_KEEP_S,
    ) -> None:
        if not token:
            raise ValueError("engine worker token is empty")
        self._token = token
        self._runners = runners
        self._idle_s = idle_s
        self._job_keep_s = job_keep_s
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._idempotency: dict[str, str] = {}
        self._queues: dict[str, deque[str]] = {
            name: deque() for name in ("train", "strength", "evaluate")
        }
        self._running: dict[str, int] = {name: 0 for name in ("train", "strength", "evaluate")}
        self._play_open = False
        self._play_last = 0.0
        self._closed = False
        self._threads = [
            threading.Thread(target=self._drain, args=(name,), name=f"engine-{name}", daemon=True)
            for name in self._queues
        ]
        for thread in self._threads:
            thread.start()
        _install_engine_log_handler()

    def handle(
        self, method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, Any]]:
        if not self._authorized(headers):
            return 401, {"error": "unauthorized"}
        self._expire_play()
        self._expire_jobs()
        if method == "GET" and path == "/health":
            return 200, self._health()
        if method == "GET" and path.startswith("/jobs/") and path.endswith("/model"):
            return self._model_status(path.removeprefix("/jobs/").removesuffix("/model"))
        if method == "GET" and path.startswith("/jobs/"):
            return self._poll(path.removeprefix("/jobs/"))
        if method == "POST" and path == "/jobs":
            return self._submit(body)
        if method == "POST" and path.startswith("/jobs/") and path.endswith("/start"):
            return self._start(path.removeprefix("/jobs/").removesuffix("/start"))
        if method == "POST" and "/inputs/" in path and path.startswith("/jobs/"):
            return self._put_input(path, body)
        if method == "POST" and path == "/play":
            return self._play(body)
        return 404, {"error": "not found"}

    def model_bytes(self, job_id: str) -> tuple[int, bytes | dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return 404, {"error": f"unknown job {job_id}"}
            if job.state != "succeeded" or not job.model_bytes:
                return 409, {"error": "model is not ready"}
            return 200, job.model_bytes

    def close(self) -> None:
        self._closed = True
        for runner in self._runners.values():
            close = getattr(runner, "close", None)
            if close is not None:
                close()

    def _authorized(self, headers: dict[str, str]) -> bool:
        raw = ""
        for key, value in headers.items():
            if key.lower() == "authorization":
                raw = value
                break
        prefix = "Bearer "
        if not raw.startswith(prefix):
            return False
        offered = raw[len(prefix) :]
        if len(offered) != len(self._token):
            return False
        diff = 0
        for left, right in zip(offered, self._token, strict=True):
            diff |= ord(left) ^ ord(right)
        return diff == 0

    def _health(self) -> dict[str, Any]:
        with self._lock:
            lanes = {
                "play": 1 if self._play_open else 0,
                "train": self._running["train"],
                "strength": self._running["strength"],
                "evaluate": self._running["evaluate"],
            }
        return {
            "build_id": build_id(),
            "stockfish_path": get_optional_env_variable("STOCKFISH_PATH"),
            "lanes": lanes,
            "contracts": advertised_contracts(),
            "direct_inputs": True,
        }

    def _submit(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, {"error": "invalid json"}
        op = str(message.get("op") or "")
        payload = message.get("payload")
        if not isinstance(payload, dict):
            return 400, {"error": "payload must be an object"}
        try:
            lane = lane_for(op)
        except KeyError:
            return 400, {"error": f"unknown op {op}"}
        if lane.name == "play":
            return 400, {"error": "play ops use /play"}
        key = message.get("idempotency_key")
        with self._lock:
            if isinstance(key, str) and key:
                existing_id = self._idempotency.get(key)
                existing = self._jobs.get(existing_id or "")
                if existing is not None and existing.state != "failed":
                    return 200, {"job_id": existing.job_id, "state": existing.state}
            direct = bool(payload.get("direct_inputs"))
            job = Job(
                job_id=uuid.uuid4().hex,
                op=op,
                lane=lane.name,
                payload=payload,
                state="waiting_inputs" if direct else "queued",
            )
            self._jobs[job.job_id] = job
            if isinstance(key, str) and key:
                self._idempotency[key] = job.job_id
            if not direct:
                self._queues[lane.name].append(job.job_id)
        logger.info("Engine job queued op=%s lane=%s id=%s", op, lane.name, job.job_id)
        return 202, {"job_id": job.job_id, "state": job.state}

    def _put_input(self, path: str, body: bytes) -> tuple[int, dict[str, Any]]:
        rest = path.removeprefix("/jobs/")
        job_id, _, name = rest.partition("/inputs/")
        if name not in _INPUT_NAMES or not body:
            return 400, {"error": "input name or body is invalid"}
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return 404, {"error": f"unknown job {job_id}"}
            if job.state != "waiting_inputs":
                return 409, {"error": "job is not waiting for inputs"}
            job.inputs[name] = body
        return 200, {"job_id": job_id, "input": name, "bytes": len(body)}

    def _start(self, job_id: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return 404, {"error": f"unknown job {job_id}"}
            if job.state != "waiting_inputs":
                return 200, {"job_id": job.job_id, "state": job.state}
            if "batch" not in job.inputs:
                return 409, {"error": "batch input is missing"}
            job.state = "queued"
            self._queues[job.lane].append(job.job_id)
        return 202, {"job_id": job_id, "state": "queued"}

    def _model_status(self, job_id: str) -> tuple[int, dict[str, Any]]:
        status, payload = self.model_bytes(job_id)
        if isinstance(payload, dict):
            return status, payload
        return 200, {"job_id": job_id, "bytes": len(payload)}

    def _poll(self, job_path: str) -> tuple[int, dict[str, Any]]:
        job_id, _, query = job_path.partition("?")
        after = _after_cursor(query)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return 404, {"error": f"unknown job {job_id}"}
            logs, log_next = job.logs_after(after)
            return 200, {
                "job_id": job.job_id,
                "state": job.state,
                "result": job.result,
                "error": job.error,
                "logs": logs,
                "log_next": log_next,
            }

    def _play(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, {"error": "invalid json"}
        op = str(message.get("op") or "")
        payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}
        try:
            lane = lane_for(op)
        except KeyError:
            return 400, {"error": f"unknown op {op}"}
        if lane.name != "play":
            return 400, {"error": "not a play op"}
        runner = self._runners.get("play")
        if runner is None:
            return 500, {"error": "play runner is not configured"}
        with self._lock:
            if op == "load_model":
                decision = admit(op, running=1 if self._play_open else 0)
                if decision == "busy":
                    return 409, {"error": "engine is busy"}
                self._play_open = True
                self._play_last = time.monotonic()
            elif not self._play_open:
                return 409, {"error": "play model is not loaded"}
            else:
                self._play_last = time.monotonic()
        try:
            result = runner(op, payload)
        except Exception as exc:
            if op == "load_model":
                with self._lock:
                    self._play_open = False
            logger.warning("Play op failed op=%s error=%s", op, type(exc).__name__)
            return 500, {"error": f"{type(exc).__name__}: {exc}"}
        if op == "unload_model":
            with self._lock:
                self._play_open = False
        return 200, result if isinstance(result, dict) else {"result": result}

    def _drain(self, lane_name: str) -> None:
        """Run this lane's jobs one at a time. The cap is the single thread."""
        while not self._closed:
            with self._lock:
                queue = self._queues[lane_name]
                if not queue or self._running[lane_name] >= 1:
                    job_id = None
                else:
                    job_id = queue.popleft()
                    job = self._jobs[job_id]
                    job.state = "running"
                    self._running[lane_name] += 1
            if job_id is None:
                time.sleep(0.05)
                continue
            self._execute(job_id)

    def _execute(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            op = job.op
            payload = dict(job.payload)
            inputs = dict(job.inputs)
            lane_name = job.lane
        if inputs:
            payload["direct_inputs"] = True
            payload["_inputs"] = inputs
        runner = self._runners.get(lane_name)
        started = time.monotonic()
        result: Any = None
        model_bytes: bytes | None = None
        state = "failed"
        error: str | None = "engine job did not finish"
        token = engine_log_sink.set(lambda line: self._append_log(job_id, line))
        try:
            try:
                if runner is None:
                    raise RuntimeError(f"no runner for {lane_name}")
                result = runner(op, payload)
                if isinstance(result, dict) and isinstance(
                    result.get("model_bytes"), (bytes, bytearray)
                ):
                    model_bytes = bytes(result.pop("model_bytes"))
                else:
                    model_bytes = None
                state = "succeeded"
                error = None
            except Exception as exc:
                result = None
                state = "failed"
                error = f"{type(exc).__name__}: {exc}"
                logger.warning("Engine job failed op=%s error=%s", op, type(exc).__name__)
            elapsed = time.monotonic() - started
            logger.info("Engine job finished op=%s state=%s duration_s=%.2f", op, state, elapsed)
        finally:
            engine_log_sink.reset(token)
            with self._lock:
                job = self._jobs[job_id]
                job.state = state
                job.result = result
                job.error = error
                job.finished = time.monotonic()
                job.inputs.clear()
                if state == "succeeded" and model_bytes:
                    job.model_bytes = model_bytes
                self._running[lane_name] = max(0, self._running[lane_name] - 1)

    def _append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.add_log(line)

    def _expire_jobs(self) -> None:
        """Drop finished jobs, and uploads that never started, so memory does not grow."""
        now = time.monotonic()
        with self._lock:
            stale = [
                job_id
                for job_id, job in self._jobs.items()
                if (
                    job.state in {"succeeded", "failed"}
                    and job.finished is not None
                    and now - job.finished >= self._job_keep_s
                )
                or (job.state == "waiting_inputs" and now - job.created >= self._job_keep_s)
            ]
            for job_id in stale:
                self._jobs.pop(job_id, None)
            if stale:
                gone = set(stale)
                self._idempotency = {
                    key: job_id for key, job_id in self._idempotency.items() if job_id not in gone
                }

    def _expire_play(self) -> None:
        with self._lock:
            if not self._play_open:
                return
            if time.monotonic() - self._play_last < self._idle_s:
                return
            self._play_open = False
        runner = self._runners.get("play")
        if runner is not None:
            try:
                runner("unload_model", {})
            except Exception:
                logger.warning("Play idle unload failed", exc_info=True)
        logger.info("Play model unloaded after idle")


class _EngineLogHandler(logging.Handler):
    """Copy records from the drain thread onto the job the poll will return."""

    def emit(self, record: logging.LogRecord) -> None:
        sink = engine_log_sink.get()
        if sink is None:
            return
        try:
            sink(record.getMessage())
        except Exception:
            return


def _install_engine_log_handler() -> None:
    parent = logging.getLogger("chess_teacher")
    if any(isinstance(handler, _EngineLogHandler) for handler in parent.handlers):
        return
    parent.addHandler(_EngineLogHandler())


def _after_cursor(query: str) -> int:
    for part in query.split("&"):
        if not part.startswith("after="):
            continue
        raw = part.removeprefix("after=")
        if raw.isdigit():
            return int(raw)
    return 0


def serve(token: str, host: str, port: int, runners: dict[str, Runner] | None = None) -> None:
    """Bind until the process is killed. ``runners`` defaults to the real children."""
    app = EngineWorkerApp(token, runners if runners is not None else default_runners())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            limit = _MAX_INPUT if "/inputs/" in self.path else _MAX_BODY
            if length > limit:
                self._send(413, {"error": "body too large"})
                return
            body = self.rfile.read(length) if length else b""
            if method == "GET" and self.path.endswith("/model"):
                if not app._authorized(dict(self.headers)):
                    self._send(401, {"error": "unauthorized"})
                    return
                status, payload = app.model_bytes(
                    self.path.removeprefix("/jobs/").removesuffix("/model")
                )
                if isinstance(payload, dict):
                    self._send(status, payload)
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            status, payload = app.handle(method, self.path, dict(self.headers), body)
            self._send(status, payload)

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    logger.info("Engine worker listening host=%s port=%s", host, port)
    try:
        server.serve_forever()
    finally:
        app.close()
        server.server_close()


def default_runners() -> dict[str, Runner]:
    from chess_teacher.pipelines.neural_network.worker.engine_worker_runners import (
        evaluate_runner,
        play_runner,
        strength_runner,
        train_runner,
    )

    return {
        "train": train_runner,
        "evaluate": evaluate_runner,
        "strength": strength_runner,
        "play": play_runner,
    }
