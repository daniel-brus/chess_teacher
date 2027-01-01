"""Warm eval engines: reuse, crash recovery, idle shutdown, and remote chunks."""

from __future__ import annotations

import threading
import time
from typing import Any

import chess
import pytest

from chess_teacher.pipelines.fen_eval_cache import eval_worker, service
from chess_teacher.pipelines.fen_eval_cache.engine_pool import EvalEnginePool, work_batches
from chess_teacher.pipelines.fen_eval_cache.keys import position_key
from chess_teacher.pipelines.fen_eval_cache.service import (
    FenEvalRequest,
    PositionEvalService,
    _ComputeJob,
)
from chess_teacher.pipelines.fen_eval_cache.store import MemoryEvalStore
from chess_teacher.utils.engine_worker import client as client_module
from chess_teacher.utils.engine_worker.errors import EngineWorkerUnreachableError


class _Fleet:
    def __init__(self, failures: int = 0) -> None:
        self.engines: list[_FakeEngine] = []
        self.failures = failures
        self.lock = threading.Lock()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        engine = _FakeEngine(self)
        with self.lock:
            self.engines.append(engine)
        return engine

    @property
    def running(self) -> list[_FakeEngine]:
        return [engine for engine in self.engines if engine.state == "running"]


class _FakeEngine:
    def __init__(self, fleet: _Fleet) -> None:
        self.fleet = fleet
        self.depth = 12
        self.engine_name = service.DEFAULT_ENGINE_NAME
        self.state = "new"

    def __enter__(self) -> _FakeEngine:
        self.state = "running"
        return self

    def __exit__(self, *args: object) -> None:
        self.state = "stopped"

    def kill(self) -> None:
        self.state = "killed"

    def set_depth(self, depth: int) -> None:
        self.depth = depth

    def evaluate_white_pov_pawns(self, fen: str) -> float:
        del fen
        with self.fleet.lock:
            if self.fleet.failures > 0:
                self.fleet.failures -= 1
                raise BrokenPipeError("engine died")
        return 0.5

    def evaluate_all_legal_moves_white_pov(self, fen: str, *, num_nodes: int) -> dict:
        del fen, num_nodes
        return {"e2e4": 0.5}


def _fens(count: int) -> list[str]:
    out = []
    for first in list(chess.Board().legal_moves):
        board = chess.Board()
        board.push(first)
        out.append(board.fen())
    return out[:count]


def _job(fen: str) -> _ComputeJob:
    return _ComputeJob(epd=position_key(fen), fen=fen, ply=2, eval_depth=12, candidate_nodes=1000)


def _same(_engine: Any, job: int) -> int:
    return job


def test_work_batches_keep_order() -> None:
    batches = work_batches(list(range(4000)), 4)
    assert [job for batch in batches for job in batch] == list(range(4000))
    assert max(len(batch) for batch in batches) <= 80


def test_pool_reuses_engines_and_keeps_order() -> None:
    fleet = _Fleet()
    pool = EvalEnginePool(3, engine_factory=fleet)
    assert pool.compute(list(range(60)), _same) == list(range(60))
    started = len(fleet.engines)
    assert 1 <= started <= 3
    assert pool.compute([7], _same) == [7]
    assert len(fleet.engines) == started
    pool.close()
    assert not fleet.running


def test_pool_retries_once_on_a_fresh_engine() -> None:
    fleet = _Fleet(failures=1)
    pool = EvalEnginePool(1, engine_factory=fleet)
    assert pool.compute(["a", "b"], lambda engine, fen: engine.evaluate_white_pov_pawns(fen)) == [
        0.5,
        0.5,
    ]
    assert [engine.state for engine in fleet.engines] == ["killed", "running"]
    pool.close()


def test_pool_recovers_after_a_failed_batch() -> None:
    fleet = _Fleet(failures=2)
    pool = EvalEnginePool(1, engine_factory=fleet)

    def score(engine: Any, fen: str) -> float:
        return engine.evaluate_white_pov_pawns(fen)

    with pytest.raises(BrokenPipeError):
        pool.compute(["a"], score)
    assert pool.engine_count == 0
    assert pool.compute(["a"], score) == [0.5]
    pool.close()


def test_pool_start_failure_releases_the_slot() -> None:
    def broken() -> Any:
        raise FileNotFoundError("no stockfish")

    pool = EvalEnginePool(2, engine_factory=broken)
    with pytest.raises(FileNotFoundError):
        pool.compute(list(range(10)), _same)
    assert pool.engine_count == 0


def test_pool_stops_idle_engines_and_restarts() -> None:
    fleet = _Fleet()
    pool = EvalEnginePool(2, idle_s=0.05, engine_factory=fleet)
    pool.compute([1, 2], _same)
    deadline = time.monotonic() + 5
    while fleet.running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not fleet.running
    assert pool.engine_count == 0
    assert pool.compute([3], _same) == [3]
    pool.close()


def test_pool_close_during_work_stops_busy_engine_afterwards() -> None:
    fleet = _Fleet()
    pool = EvalEnginePool(1, engine_factory=fleet)
    pool.compute([1], lambda _engine, _job: pool.close())
    assert not fleet.running
    assert pool.engine_count == 0


def test_concurrent_callers_share_the_engine_limit() -> None:
    fleet = _Fleet()
    pool = EvalEnginePool(2, engine_factory=fleet)

    def slow(_engine: Any, job: int) -> int:
        time.sleep(0.002)
        return job

    callers = [threading.Thread(target=pool.compute, args=(list(range(40)), slow)) for _ in "ab"]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(10)
    assert len(fleet.engines) <= 2
    pool.close()


@pytest.fixture
def local_service(monkeypatch: pytest.MonkeyPatch) -> tuple[PositionEvalService, _Fleet]:
    monkeypatch.setattr(service, "_remote_eval_enabled", lambda: False)
    fleet = _Fleet()
    svc = PositionEvalService(store=MemoryEvalStore(), n_workers=2)
    svc._pool = EvalEnginePool(2, engine_factory=fleet)
    return svc, fleet


def test_service_keeps_engines_warm_until_released(local_service) -> None:
    svc, fleet = local_service
    service.reset_position_eval_service_for_tests(svc)
    try:
        fens = _fens(6)
        svc.evaluate_many([FenEvalRequest(fen) for fen in fens[:4]])
        assert fleet.running
        started = len(fleet.engines)
        result = svc.evaluate(fens[5], eval_depth=8)
        assert result.eval_depth == 8
        assert len(fleet.engines) == started
        assert any(engine.depth == 8 for engine in fleet.engines)
        service.close_position_eval_engines()
        assert not fleet.running
    finally:
        service.reset_position_eval_service_for_tests()


def test_remote_chunk_respects_byte_limit() -> None:
    jobs = [_job(fen) for fen in _fens(10)]
    assert service._remote_chunk(jobs, 10**9)[0] == jobs
    chunk, payload = service._remote_chunk(jobs, 700)
    assert 1 < len(chunk) < 10
    assert chunk == jobs[: len(chunk)]
    assert len(payload) == len(chunk)
    assert service._remote_chunk(jobs, 1)[0] == jobs[:1]


@pytest.mark.parametrize(
    ("current", "done", "elapsed", "expected"),
    [
        (200, 200, 5.0, 400),
        (1600, 1600, 10.0, 2000),
        (1000, 1000, 120.0, 1000),
        (1000, 1000, 240.0, 500),
        (400, 400, 900.0, 200),
        (1000, 3, 1.0, 1000),
    ],
)
def test_remote_chunk_size_adapts(current: int, done: int, elapsed: float, expected: int) -> None:
    size = service._next_remote_chunk(current, done, elapsed, target_s=120, low=200, high=2000)
    assert size == expected


def test_remote_eval_sends_every_job_in_order(local_service, monkeypatch) -> None:
    svc, fleet = local_service
    sent: list[list[str]] = []

    class _Up:
        def run(self, op: str, payload: dict) -> Any:
            sent.append([job["fen"] for job in payload["jobs"]])
            return {
                "engine": payload["engine"],
                "results": [
                    {
                        "epd": job["epd"],
                        "eval_white_pov": 0.1,
                        "eval_depth": 12,
                        "candidates": {},
                        "candidate_nodes": 0,
                    }
                    for job in payload["jobs"]
                ],
            }

    monkeypatch.setattr(service, "_remote_eval_enabled", lambda: True)
    monkeypatch.setattr(client_module, "EngineWorkerClient", _Up)
    monkeypatch.setattr(client_module, "EVAL_CHUNK_START", 4)
    logged: list[str] = []
    monkeypatch.setattr(service.logger, "info", lambda msg, *args: logged.append(msg % args))
    fens = _fens(14)
    assert len(svc.evaluate_many([FenEvalRequest(fen) for fen in fens])) == 14
    assert [len(chunk) for chunk in sent] == [4, 8, 2]
    progress = [line.split(" duration_s=") for line in logged if "Remote eval progress" in line]
    assert [head for head, _ in progress] == [
        "Remote eval progress 4/14 positions chunk=4",
        "Remote eval progress 12/14 positions chunk=8",
        "Remote eval progress 14/14 positions chunk=2",
    ]
    assert progress[0][1].endswith("next_chunk=8")
    assert [fen for chunk in sent for fen in chunk] == fens
    assert not fleet.engines


def test_unreachable_worker_falls_back_to_the_pool(local_service, monkeypatch) -> None:
    svc, fleet = local_service

    class _Down:
        def run(self, op: str, payload: dict) -> Any:
            raise EngineWorkerUnreachableError("down")

    monkeypatch.setattr(service, "_remote_eval_enabled", lambda: True)
    monkeypatch.setattr(client_module, "EngineWorkerClient", _Down)
    results = svc.evaluate_many([FenEvalRequest(fen) for fen in _fens(4)])
    assert len(results) == 4
    assert fleet.running
    svc.close()


def test_eval_worker_reuses_its_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    fleet = _Fleet()
    monkeypatch.setattr(eval_worker, "_POOL", EvalEnginePool(2, engine_factory=fleet))
    jobs = [_job(fen) for fen in _fens(4)]
    first = eval_worker.evaluate_jobs(jobs)
    started = len(fleet.engines)
    assert [row["epd"] for row in first] == [job.epd for job in jobs]
    assert eval_worker.evaluate_jobs(jobs[:1])[0]["eval_white_pov"] == 0.5
    assert len(fleet.engines) == started
    eval_worker.close_eval_worker()
    assert not fleet.running


def test_bulk_lane_marks_remote_evals_only_inside_the_context(local_service, monkeypatch) -> None:
    svc, _fleet = local_service
    sent: list[object] = []

    class _Up:
        def run(self, op: str, payload: dict) -> Any:
            sent.append(payload.get("bulk"))
            return {"engine": payload["engine"], "results": []}

    monkeypatch.setattr(service, "_remote_eval_enabled", lambda: True)
    monkeypatch.setattr(client_module, "EngineWorkerClient", _Up)
    with service.bulk_eval_lane():
        svc.evaluate_many([FenEvalRequest(_fens(1)[0])])
    svc.evaluate_many([FenEvalRequest(_fens(1)[0])])
    assert sent == [True, None]
