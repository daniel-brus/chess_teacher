"""Stockfish child for remote eval batches. JSON lines on stdin and stdout. No TensorFlow."""

from __future__ import annotations

import json
import sys
from functools import partial

from chess_teacher.pipelines.fen_eval_cache.engine_pool import EvalEnginePool
from chess_teacher.pipelines.fen_eval_cache.service import (
    DEFAULT_ENGINE_NAME,
    PositionEval,
    _compute_on_pooled_engine,
    _ComputeJob,
    _default_workers,
)
from chess_teacher.pipelines.fen_eval_cache.store import StoredEval
from chess_teacher.utils.chess_utils import StockfishEngine
from chess_teacher.utils.logging import get_logger

logger = get_logger()

_POOL: EvalEnginePool | None = None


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


def _compute_checked(
    expected: str | None, engine: StockfishEngine, job: _ComputeJob
) -> PositionEval | None:
    if expected and engine.engine_name != expected:
        raise RuntimeError(
            f"engine worker runs {engine.engine_name}, caller expects {expected}; "
            "update the engine worker image"
        )
    return _compute_on_pooled_engine(engine, job)


def evaluate_jobs(jobs: list[_ComputeJob], expected_engine: str | None = None) -> list[dict]:
    """Score one batch. Engines stay up for the next batch in this process."""
    global _POOL
    if not jobs:
        return []
    if _POOL is None:
        _POOL = EvalEnginePool(_default_workers(), depth=jobs[0].eval_depth)
    computed = _POOL.compute(jobs, partial(_compute_checked, expected_engine))
    return [_result_payload(item) for item in computed if item is not None]


def _result_payload(computed: PositionEval) -> dict:
    return {
        "epd": computed.epd,
        "eval_white_pov": computed.eval_white_pov,
        "eval_depth": computed.eval_depth,
        "candidates": computed.candidates,
        "candidate_nodes": computed.candidate_nodes,
        "engine": computed.engine,
    }


def close_eval_worker() -> None:
    global _POOL
    pool = _POOL
    _POOL = None
    if pool is not None:
        pool.close()


def main() -> None:
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            message = json.loads(line)
            if message.get("op") == "shutdown":
                break
            try:
                jobs = [_job(item) for item in message.get("jobs") or []]
                expected = message.get("engine")
                results = evaluate_jobs(jobs, expected)
                engine = results[0]["engine"] if results else (expected or DEFAULT_ENGINE_NAME)
                reply = {"ok": True, "results": results, "engine": engine}
            except Exception as exc:
                logger.exception("Eval batch failed")
                reply = {"ok": False, "error": str(exc) or type(exc).__name__}
            # Echoed on stderr so the parent knows every earlier log line arrived.
            marker = message.get("log_marker")
            if marker:
                sys.stderr.write(f"\n{marker}\n")
                sys.stderr.flush()
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    finally:
        close_eval_worker()


if __name__ == "__main__":
    main()
