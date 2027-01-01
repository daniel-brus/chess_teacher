"""Remote eval worker job parsing."""

from __future__ import annotations

from chess_teacher.pipelines.fen_eval_cache.eval_worker import _job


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
