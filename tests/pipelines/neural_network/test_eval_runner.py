"""Long-lived eval child, exercised against a fake child process."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from chess_teacher.pipelines.neural_network.worker import engine_worker_runners as runners
from chess_teacher.pipelines.neural_network.worker.engine_worker_log import engine_log_sink

_FAKE_CHILD = """
import json, os, sys, time
for raw in sys.stdin:
    message = json.loads(raw)
    if message.get("op") == "shutdown":
        break
    name = message["jobs"][0]
    if name == "crash":
        sys.exit(3)
    if name == "hang":
        time.sleep(60)
    sys.stderr.write(f"log {name}\\n")
    sys.stderr.write(message["log_marker"] + "\\n")
    sys.stderr.flush()
    if name == "fail":
        reply = {"ok": False, "error": "boom"}
    else:
        reply = {"ok": True, "results": [os.getpid()]}
    print(json.dumps(reply), flush=True)
"""


@pytest.fixture(autouse=True)
def fake_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "fake_eval.py"
    script.write_text(_FAKE_CHILD, encoding="utf-8")
    monkeypatch.setattr(runners, "_EVAL_COMMAND", [sys.executable, str(script)])
    yield
    runners.evaluate_runner_close()


def _run(name: str, logs: list[str] | None = None) -> int:
    token = engine_log_sink.set(None if logs is None else logs.append)
    try:
        return runners.evaluate_runner("evaluate_positions", {"jobs": [name]})["results"][0]
    finally:
        engine_log_sink.reset(token)


def test_child_is_reused_and_logs_follow_each_job() -> None:
    first: list[str] = []
    second: list[str] = []
    pid = _run("one", first)
    assert _run("two", second) == pid
    assert first == ["log one"]
    assert second == ["log two"]


@pytest.mark.parametrize(("name", "error"), [("crash", "exited"), ("fail", "boom")])
def test_failed_child_is_replaced(name: str, error: str) -> None:
    _run("one")
    child = runners.evaluate_runner.child
    assert child is not None
    with pytest.raises(RuntimeError, match=error):
        _run(name)
    assert not child.alive()
    assert runners.evaluate_runner.child is None
    assert _run("two")


def test_timeout_kills_the_child(monkeypatch: pytest.MonkeyPatch) -> None:
    _run("one")
    child = runners.evaluate_runner.child
    assert child is not None
    monkeypatch.setattr(runners, "_EVAL_TIMEOUT_S", 0.2)
    with pytest.raises(RuntimeError, match="timed out"):
        _run("hang")
    assert not child.alive()


def test_idle_child_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runners, "_EVAL_IDLE_S", 0.1)
    _run("one")
    child = runners.evaluate_runner.child
    assert child is not None
    child.process.wait(timeout=10)
    assert child.process.returncode == 0
    assert _run("two")


def test_close_aborts_a_running_batch() -> None:
    _run("one")
    child = runners.evaluate_runner.child
    assert child is not None
    errors: list[str] = []

    def hang() -> None:
        try:
            _run("hang")
        except RuntimeError as exc:
            errors.append(str(exc))

    caller = threading.Thread(target=hang)
    caller.start()
    deadline = time.monotonic() + 5
    while child.idle_timer is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    runners.evaluate_runner_close()
    caller.join(10)
    assert errors == ["evaluate worker exited"]


def test_real_eval_worker_speaks_the_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    src = str(Path(runners.__file__).resolve().parents[4])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setattr(
        runners,
        "_EVAL_COMMAND",
        [sys.executable, "-m", "chess_teacher.pipelines.fen_eval_cache.eval_worker"],
    )
    assert runners.evaluate_runner("evaluate_positions", {"jobs": []})["results"] == []
    child = runners.evaluate_runner.child
    assert child is not None
    assert child._drained.is_set()
    runners.evaluate_runner_close()
    assert child.process.returncode == 0


def test_bulk_lane_has_its_own_child() -> None:
    try:
        regular = _run("one")
        bulk = runners.evaluate_bulk_runner("evaluate_positions", {"jobs": ["two"]})["results"][0]
        assert bulk != regular
        runners.evaluate_runner_close()
        again = runners.evaluate_bulk_runner("evaluate_positions", {"jobs": ["three"]})
        assert again["results"][0] == bulk
    finally:
        runners.evaluate_bulk_runner.close()
