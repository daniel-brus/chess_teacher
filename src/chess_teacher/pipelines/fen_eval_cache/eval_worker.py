"""Stockfish child for one enrichment chunk. JSON on stdin and stdout. No TensorFlow."""

from __future__ import annotations

import json
import sys

from chess_teacher.pipelines.fen_eval_cache.service import (
    _compute_with_engine,
    _ComputeJob,
    _max_depth,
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
    return _ComputeJob(
        epd=str(raw["epd"]),
        fen=str(raw["fen"]),
        ply=raw.get("ply"),
        eval_depth=int(raw["eval_depth"]),
        candidate_nodes=int(raw["candidate_nodes"]),
        need_scalar=bool(raw.get("need_scalar", True)),
        need_candidates=bool(raw.get("need_candidates", True)),
        existing=stored,
    )


def main() -> None:
    message = json.load(sys.stdin)
    jobs = [_job(item) for item in message.get("jobs") or []]
    results: list[dict] = []
    if jobs:
        with StockfishEngine(depth=_max_depth(jobs)) as engine:
            for job in jobs:
                computed = _compute_with_engine(engine, job)
                if computed is None:
                    continue
                results.append({
                    "epd": computed.epd,
                    "eval_white_pov": computed.eval_white_pov,
                    "eval_depth": computed.eval_depth,
                    "candidates": computed.candidates,
                    "candidate_nodes": computed.candidate_nodes,
                })
    json.dump({"results": results}, sys.stdout)


if __name__ == "__main__":
    main()
