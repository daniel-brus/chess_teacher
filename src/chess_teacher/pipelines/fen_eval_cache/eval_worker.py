"""Stockfish child for one enrichment chunk. JSON on stdin and stdout. No TensorFlow."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

from chess_teacher.pipelines.fen_eval_cache.service import (
    PositionEval,
    _compute_job_chunk_worker,
    _compute_with_engine,
    _ComputeJob,
    _default_workers,
    _max_depth,
    _split_jobs,
)
from chess_teacher.pipelines.fen_eval_cache.store import StoredEval
from chess_teacher.utils.chess_utils import StockfishEngine


def _job(raw: dict) -> _ComputeJob:
    existing = raw.get("existing")
    stored = None
    if isinstance(existing, dict):
        stored = StoredEval(
            epd=str(existing["epd"]),
            engine=str(existing.get("engine") or "stockfish"),
            eval_white_pov=float(existing["eval_white_pov"]),
            eval_depth=int(existing["eval_depth"]),
            candidates=dict(existing.get("candidates") or {}),
            candidate_nodes=int(existing.get("candidate_nodes") or 0),
        )
    candidate_nodes = int(raw["candidate_nodes"])
    need_candidates = bool(raw.get("need_candidates", candidate_nodes > 0))
    return _ComputeJob(
        epd=str(raw["epd"]),
        fen=str(raw["fen"]),
        ply=raw.get("ply"),
        eval_depth=int(raw["eval_depth"]),
        candidate_nodes=candidate_nodes,
        need_scalar=bool(raw.get("need_scalar", True)),
        need_candidates=need_candidates and candidate_nodes > 0,
        existing=stored,
    )


def evaluate_jobs(jobs: list[_ComputeJob]) -> list[dict]:
    """Score one chunk. Several Stockfish processes run when more than one worker is configured."""
    if not jobs:
        return []
    workers = _default_workers()
    if workers <= 1 or len(jobs) < 2:
        return _evaluate_serial(jobs)
    chunks = _split_jobs(jobs, workers)
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        futures = [pool.submit(_compute_job_chunk_worker, chunk, None) for chunk in chunks]
        for future in futures:
            for computed in future.result().values():
                results.append(_result_payload(computed))
    return results


def _evaluate_serial(jobs: list[_ComputeJob]) -> list[dict]:
    results: list[dict] = []
    with StockfishEngine(depth=_max_depth(jobs)) as engine:
        for job in jobs:
            computed = _compute_with_engine(engine, job)
            if computed is None:
                continue
            results.append(_result_payload(computed))
    return results


def _result_payload(computed: PositionEval) -> dict:
    return {
        "epd": computed.epd,
        "eval_white_pov": computed.eval_white_pov,
        "eval_depth": computed.eval_depth,
        "candidates": computed.candidates,
        "candidate_nodes": computed.candidate_nodes,
    }


def main() -> None:
    message = json.load(sys.stdin)
    jobs = [_job(item) for item in message.get("jobs") or []]
    json.dump({"results": evaluate_jobs(jobs)}, sys.stdout)


if __name__ == "__main__":
    main()
