"""Remote eval worker job parsing and worker limits."""

from __future__ import annotations

import chess

from chess_teacher.pipelines.fen_eval_cache.engine_pool import work_batches
from chess_teacher.pipelines.fen_eval_cache.eval_worker import _job
from chess_teacher.pipelines.fen_eval_cache.keys import position_key
from chess_teacher.pipelines.fen_eval_cache.service import PositionEvalService, _ComputeJob
from chess_teacher.utils.chess_utils import stockfish
from chess_teacher.utils.chess_utils.stockfish import stockfish_worker_count


def test_eval_worker_treats_zero_candidate_nodes_as_scalar_only() -> None:
    job = _job({
        "epd": "start",
        "fen": "start",
        "ply": 1,
        "eval_depth": 12,
        "candidate_nodes": 0,
        "need_scalar": True,
        "need_candidates": True,
    })
    assert job.need_candidates is False
    assert job.candidate_nodes == 0


def test_worker_count_caps_at_four(monkeypatch) -> None:
    monkeypatch.setattr(
        "chess_teacher.utils.chess_utils.stockfish.os.cpu_count",
        lambda: 16,
    )
    monkeypatch.setattr(
        "chess_teacher.utils.chess_utils.stockfish.os.sched_getaffinity",
        lambda _pid: set(range(16)),
        raising=False,
    )
    monkeypatch.setenv("STOCKFISH_WORKERS", "15")
    assert stockfish_worker_count() == 4
    monkeypatch.setenv("STOCKFISH_WORKERS", "2")
    assert stockfish_worker_count() == 2
    monkeypatch.delenv("STOCKFISH_WORKERS", raising=False)
    assert stockfish_worker_count() == 4


def test_service_caps_explicit_worker_count() -> None:
    service = PositionEvalService(n_workers=15)
    assert service.n_workers == 4
    service.close()


def test_work_batches_give_each_worker_several_slices() -> None:
    fen = chess.STARTING_FEN
    jobs = [
        _ComputeJob(
            epd=f"{position_key(fen)}-{index}",
            fen=fen,
            ply=1,
            eval_depth=12,
            candidate_nodes=0,
            need_scalar=True,
            need_candidates=False,
        )
        for index in range(20)
    ]
    batches = work_batches(jobs, 4)
    assert len(batches) > 4
    assert sum(len(batch) for batch in batches) == 20


def test_worker_count_logs_its_choice(monkeypatch) -> None:
    logged: list[str] = []

    class _Log:
        def info(self, message, *args):
            logged.append("info " + message % args)

        def warning(self, message, *args):
            logged.append("warning " + message % args)

    monkeypatch.setattr(stockfish, "_logger", _Log())
    monkeypatch.setattr(
        stockfish.os, "sched_getaffinity", lambda _pid: set(range(4)), raising=False
    )
    monkeypatch.setenv("STOCKFISH_WORKERS", "4")
    assert stockfish_worker_count() == 3
    assert stockfish_worker_count(2) == 2
    assert logged[0].startswith("warning Capping Stockfish workers from 4 to 3")
    assert logged[1].startswith("info Using 2 Stockfish worker(s)")
