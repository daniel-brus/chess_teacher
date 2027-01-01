"""Child processes the HTTP server starts."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from chess_teacher.pipelines.neural_network.worker.engine_batch import load_training_batch
from chess_teacher.pipelines.neural_network.worker.engine_worker_log import (
    EngineLogSink,
    engine_log_sink,
)
from chess_teacher.utils.engine_worker.client import EVALUATE_DEADLINE_S
from chess_teacher.utils.engine_worker.transfer import download_url, upload_put
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.step_process import StepProcess

logger = get_logger()

_TRAIN: StepProcess | None = None
_PLAY: subprocess.Popen[str] | None = None
# Below the client deadline, so a hang always ends as a worker failure.
_EVAL_TIMEOUT_S = EVALUATE_DEADLINE_S - 120
# Longer than the pool's own idle timeout, so engines stop cleanly first.
_EVAL_IDLE_S = 5 * 60
_EVAL_LOG_DRAIN_S = 2.0
_EVAL_LOG_MARKER = "@@eval-log-end@@"
_EVAL_COMMAND = [sys.executable, "-m", "chess_teacher.pipelines.fen_eval_cache.eval_worker"]


def train_runner(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Download the batch and weights, run ``tf_worker``, PUT the new model."""
    process = _train_process()
    process.set_stderr_listener(engine_log_sink.get())
    try:
        return _train(op, payload, process)
    finally:
        process.set_stderr_listener(None)


def _train(op: str, payload: dict[str, Any], process: StepProcess) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="engine-train-") as tmp:
        root = Path(tmp)
        batch_path = root / "batch"
        raw_inputs = payload.get("_inputs")
        inputs: dict[str, Any] = raw_inputs if isinstance(raw_inputs, dict) else {}
        if isinstance(inputs.get("batch"), (bytes, bytearray)):
            batch_path.write_bytes(bytes(inputs["batch"]))
        else:
            download_url(str(payload["batch_url"]), batch_path)
        datums = load_training_batch(batch_path.read_bytes())
        if op == "fit":
            weights_path = _input_or_download(
                inputs.get("parent"), payload.get("parent_url"), root / "parent.keras"
            )
            extra = {}
            if payload.get("learning_rate") is not None:
                extra["learning_rate"] = float(payload["learning_rate"])
            fitted = process.call(
                "fit",
                datums=datums,
                weights_path=weights_path,
                epochs=payload.get("epochs"),
                batch_size=payload.get("batch_size"),
                **extra,
            )
            model_path = Path(str(fitted["model_path"]))
            model_bytes = model_path.read_bytes()
            if payload.get("direct_inputs"):
                return {"metrics": _jsonable(fitted.get("metrics")), "model_bytes": model_bytes}
            upload_put(str(payload["model_put_url"]), model_bytes)
            return {"metrics": _jsonable(fitted.get("metrics"))}
        if op == "score":
            score_model = _input_or_download(
                inputs.get("model"), payload.get("model_url"), root / "model.keras"
            )
            score_parent = _input_or_download(
                inputs.get("parent"), payload.get("parent_url"), root / "parent.keras"
            )
            if score_model is None:
                raise ValueError("score requires model weights")
            scored = process.call(
                "score",
                model_path=score_model,
                parent_weights_path=score_parent,
                datums=datums,
            )
            return {
                "candidate_eval": _metrics_json(scored.get("candidate_eval")),
                "parent_eval": _metrics_json(scored.get("parent_eval")),
            }
        weights_path = _input_or_download(
            inputs.get("weights"), payload.get("weights_url"), root / "weights.keras"
        )
        if weights_path is None:
            raise ValueError("score_weights requires weights_url")
        scored_one = process.call("score_weights", weights_path=weights_path, datums=datums)
        return {"metrics": _metrics_json(scored_one)}


class _EvalChild:
    """One long-lived eval process whose stderr follows the current job."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[str] = subprocess.Popen(
            _EVAL_COMMAND,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.sink: EngineLogSink | None = None
        self.idle_timer: threading.Timer | None = None
        self.on_idle: Callable[[_EvalChild], None] | None = None
        self._marker = ""
        self._drained = threading.Event()
        threading.Thread(target=self._read_stderr, name="engine-eval-stderr", daemon=True).start()

    def alive(self) -> bool:
        return self.process.poll() is None

    def call(
        self, jobs: list[Any], sink: EngineLogSink | None, engine: str | None = None
    ) -> dict[str, Any]:
        self.cancel_idle()
        self._marker = f"{_EVAL_LOG_MARKER}{uuid.uuid4().hex}"
        self._drained.clear()
        self.sink = sink
        try:
            reply = self._exchange({"jobs": jobs, "engine": engine, "log_marker": self._marker})
            self._drained.wait(_EVAL_LOG_DRAIN_S)
            return reply
        finally:
            self.sink = None

    def arm_idle(self) -> None:
        if self.on_idle is None:
            return
        self.idle_timer = threading.Timer(_EVAL_IDLE_S, self.on_idle, args=(self,))
        self.idle_timer.daemon = True
        self.idle_timer.start()

    def cancel_idle(self) -> None:
        if self.idle_timer is not None:
            self.idle_timer.cancel()
            self.idle_timer = None

    def stop(self) -> None:
        self.cancel_idle()
        if self.alive():
            try:
                _write(self.process, {"op": "shutdown"})
                self.process.wait(timeout=5)
            except Exception:
                self.kill()

    def kill(self) -> None:
        self.cancel_idle()
        if self.alive():
            self.process.kill()
            self.process.wait(timeout=5)

    def _read_stderr(self) -> None:
        assert self.process.stderr is not None
        for raw in iter(self.process.stderr.readline, ""):
            text = raw.rstrip("\r\n")
            if text.startswith(_EVAL_LOG_MARKER):
                if text == self._marker:
                    self._drained.set()
                continue
            sink = self.sink
            if text and sink is not None:
                sink(text)
        self._drained.set()

    def _exchange(self, message: dict[str, Any]) -> dict[str, Any]:
        stdout = self.process.stdout
        if stdout is None:
            raise RuntimeError("evaluate worker stdout is closed")
        box: dict[str, Any] = {}

        def _talk() -> None:
            # The write is inside the timeout too: a large chunk can fill the pipe.
            try:
                _write(self.process, message)
                box["line"] = stdout.readline()
            except (OSError, ValueError) as exc:
                box["error"] = exc

        talker = threading.Thread(target=_talk, name="engine-eval-io", daemon=True)
        talker.start()
        talker.join(_EVAL_TIMEOUT_S)
        if talker.is_alive():
            raise RuntimeError("evaluate worker timed out")
        line = box.get("line", "")
        if not line:
            raise RuntimeError("evaluate worker exited") from box.get("error")
        loaded = json.loads(line)
        if not isinstance(loaded, dict):
            raise RuntimeError("evaluate worker returned an invalid line")
        return loaded


class _EvalRunner:
    """One long-lived eval child. Engines stay warm between batches."""

    def __init__(self) -> None:
        self.child: _EvalChild | None = None
        self._lock = threading.Lock()

    def __call__(self, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        del op
        with self._lock:
            if self.child is None or not self.child.alive():
                if self.child is not None:
                    self.child.cancel_idle()
                self.child = _EvalChild()
                self.child.on_idle = self._expire
            child = self.child
            try:
                reply = child.call(
                    payload.get("jobs") or [], engine_log_sink.get(), payload.get("engine")
                )
            except Exception:
                self.child = None
                child.kill()
                raise
            if not reply.get("ok"):
                # The pool already retried on a fresh engine. Start the next job clean.
                self.child = None
                child.stop()
                raise RuntimeError(str(reply.get("error") or "evaluate worker failed"))
            child.arm_idle()
        results = reply.get("results")
        if not isinstance(results, list):
            raise RuntimeError("evaluate worker returned an invalid body")
        return {"results": results, "engine": reply.get("engine")}

    def _expire(self, child: _EvalChild) -> None:
        with self._lock:
            if self.child is not child or child.idle_timer is not threading.current_thread():
                return
            self.child = None
            child.stop()

    def close(self) -> None:
        """Stop the eval child. A batch still running is aborted."""
        if self._lock.acquire(blocking=False):
            try:
                child, self.child = self.child, None
                if child is not None:
                    child.stop()
            finally:
                self._lock.release()
            return
        child = self.child
        if child is not None:
            child.kill()


# Each eval lane owns a child, so a bulk batch never holds up a user batch.
evaluate_runner = _EvalRunner()
evaluate_runner_close = evaluate_runner.close
evaluate_bulk_runner = _EvalRunner()


def strength_runner(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    del op
    completed = _run_module("chess_teacher.bots.strength_worker", payload, timeout=6 * 60 * 60)
    if not isinstance(completed, dict):
        raise RuntimeError("strength worker returned an invalid body")
    return completed


def play_runner(op: str, payload: dict[str, Any]) -> Any:
    """One long-lived JSON child. ``close`` is called when the HTTP server exits."""
    process = _play_process()
    _write(process, {"op": op, "payload": payload})
    reply = _read(process)
    if not reply.get("ok"):
        raise RuntimeError(str(reply.get("error") or op))
    result = reply.get("result")
    return result if isinstance(result, dict) else {}


def play_runner_close() -> None:
    global _PLAY
    process = _PLAY
    _PLAY = None
    if process is None or process.poll() is not None:
        return
    try:
        _write(process, {"op": "shutdown", "payload": {}})
        process.wait(timeout=5)
    except Exception:
        process.kill()


play_runner.close = play_runner_close  # type: ignore[attr-defined]


def _train_process() -> StepProcess:
    global _TRAIN
    if _TRAIN is None or not _TRAIN.running:
        _TRAIN = StepProcess(
            "chess_teacher.pipelines.neural_network.worker.tf_worker",
            capture_stderr=True,
        )
        _TRAIN.start()
    return _TRAIN


def _play_process() -> subprocess.Popen[str]:
    global _PLAY
    if _PLAY is None or _PLAY.poll() is not None:
        _PLAY = subprocess.Popen(
            [sys.executable, "-m", "chess_teacher.bots.play_worker", "--json"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
    return _PLAY


def _optional_download(url: object, dest: Path) -> Path | None:
    if not isinstance(url, str) or not url:
        return None
    download_url(url, dest)
    return dest


def _input_or_download(raw: object, url: object, dest: Path) -> Path | None:
    if isinstance(raw, (bytes, bytearray)) and raw:
        dest.write_bytes(bytes(raw))
        return dest
    return _optional_download(url, dest)


def _run_module(module: str, payload: dict[str, Any], *, timeout: float) -> Any:
    sink = engine_log_sink.get()
    process = subprocess.Popen(
        [sys.executable, "-m", module],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if process.stdin is None or process.stdout is None or process.stderr is None:
        raise RuntimeError(f"{module} pipes are closed")
    stderr_lines: list[str] = []

    def _read_stderr() -> None:
        assert process.stderr is not None
        for raw in iter(process.stderr.readline, ""):
            text = raw.rstrip("\r\n")
            if not text:
                continue
            stderr_lines.append(text)
            if sink is not None:
                sink(text)

    reader = threading.Thread(target=_read_stderr, name="engine-stderr", daemon=True)
    reader.start()
    process.stdin.write(json.dumps(payload))
    process.stdin.close()
    try:
        stdout = process.stdout.read()
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
        reader.join(timeout=1)
        raise RuntimeError(f"{module} timed out") from None
    reader.join(timeout=1)
    if returncode != 0:
        detail = ("\n".join(stderr_lines) or stdout or module).strip()
        raise RuntimeError(detail[-2000:])
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{module} returned invalid JSON") from exc


def _write(process: subprocess.Popen[str], message: dict[str, Any]) -> None:
    if process.stdin is None:
        raise RuntimeError("play worker stdin is closed")
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()


def _read(process: subprocess.Popen[str]) -> dict[str, Any]:
    if process.stdout is None:
        raise RuntimeError("play worker stdout is closed")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("play worker exited")
    loaded = json.loads(line)
    if not isinstance(loaded, dict):
        raise RuntimeError("play worker returned an invalid line")
    return loaded


def _metrics_json(value: Any) -> Any:
    if value is None:
        return None
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        return _jsonable(as_dict())
    return _jsonable(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        return _jsonable(item())
    return str(value)
