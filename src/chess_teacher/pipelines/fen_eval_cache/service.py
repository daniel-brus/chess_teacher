"""Single door for Stockfish scalar + MultiPV evals."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from chess_teacher.pipelines.fen_eval_cache.engine_pool import EvalEnginePool
from chess_teacher.pipelines.fen_eval_cache.keys import position_key
from chess_teacher.pipelines.fen_eval_cache.payload import build_candidate_payload, payload_evals
from chess_teacher.pipelines.fen_eval_cache.store import (
    EvalStore,
    MemoryEvalStore,
    PostgresEvalStore,
    StoredEval,
)
from chess_teacher.utils.chess_utils import (
    MAX_STOCKFISH_WORKERS,
    STOCKFISH_ENGINE_NAME,
    StockfishEngine,
    stockfish_worker_count,
)
from chess_teacher.utils.db.client import get_db_client
from chess_teacher.utils.env_utils import get_optional_env_variable
from chess_teacher.utils.logging import get_logger

logger = get_logger()

DEFAULT_ENGINE_NAME = STOCKFISH_ENGINE_NAME
DEFAULT_EVAL_DEPTH = 10
DEFAULT_CANDIDATE_NODES = 25_000
DEFAULT_MAX_PLY = 32
DEFAULT_CAPACITY = 10_000
_UNSET = object()
_service: PositionEvalService | object | None = _UNSET
_service_lock = threading.Lock()
_bulk_lane = False


@dataclass(frozen=True, slots=True)
class FenEvalRequest:
    fen: str
    ply: int | None = None
    eval_depth: int = DEFAULT_EVAL_DEPTH
    candidate_nodes: int = 0


@dataclass(frozen=True, slots=True)
class PositionEval:
    epd: str
    eval_white_pov: float
    eval_depth: int
    candidates: dict[str, Any]
    candidate_nodes: int
    engine: str = ""

    @property
    def candidate_evals(self) -> dict[str, float]:
        return payload_evals(self.candidates)


def cache_max_ply() -> int:
    raw = get_optional_env_variable("FEN_EVAL_CACHE_MAX_PLY")
    if not raw:
        return DEFAULT_MAX_PLY
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid FEN_EVAL_CACHE_MAX_PLY=%r; using %s", raw, DEFAULT_MAX_PLY)
        return DEFAULT_MAX_PLY


def cache_capacity() -> int:
    raw = get_optional_env_variable("FEN_EVAL_CACHE_CAPACITY")
    if not raw:
        return DEFAULT_CAPACITY
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning("Invalid FEN_EVAL_CACHE_CAPACITY=%r; using %s", raw, DEFAULT_CAPACITY)
        return DEFAULT_CAPACITY


def cache_disabled() -> bool:
    raw = (get_optional_env_variable("FEN_EVAL_CACHE") or "readwrite").strip().lower()
    return raw in {"off", "0", "false", "no"}


class PositionEvalService:
    """Look up / compute / remember EPD evals. Application code must use this."""

    def __init__(
        self,
        *,
        store: EvalStore | None = None,
        compute_scalar: Callable[[str], float | None] | None = None,
        compute_candidates: Callable[[str, int], dict[str, float]] | None = None,
        max_ply: int | None = None,
        capacity: int | None = None,
        engine_name: str = DEFAULT_ENGINE_NAME,
        n_workers: int = 1,
        stockfish_path: str | None = None,
    ) -> None:
        self._memory = MemoryEvalStore()
        self._store = store
        self._compute_scalar = compute_scalar
        self._compute_candidates = compute_candidates
        self.max_ply = cache_max_ply() if max_ply is None else max_ply
        self.capacity = cache_capacity() if capacity is None else capacity
        self.engine_name = engine_name
        self.n_workers = max(1, min(n_workers, MAX_STOCKFISH_WORKERS))
        if self.n_workers < n_workers:
            logger.warning(
                "Capping Stockfish workers from %s to %s (max=%s)",
                n_workers,
                self.n_workers,
                MAX_STOCKFISH_WORKERS,
            )
        self.stockfish_path = stockfish_path
        self._remote_chunk: int | None = None
        self._pool = EvalEnginePool(self.n_workers, stockfish_path, depth=DEFAULT_EVAL_DEPTH)

    def evaluate(
        self,
        fen: str,
        ply: int | None = None,
        *,
        eval_depth: int = DEFAULT_EVAL_DEPTH,
        candidate_nodes: int = DEFAULT_CANDIDATE_NODES,
        engine: StockfishEngine | None = None,
    ) -> PositionEval:
        """Pass a FEN (or EPD); we strip clocks to the EPD key.

        ``ply=None`` still computes, but does not insert (same as ply > cap).
        Depth / nodes default to the pipeline budget.

        Pass an already-open ``engine`` to compute a miss on that process.
        It is used only when its depth matches the request, and it is not closed.
        """
        results = self.evaluate_many(
            [FenEvalRequest(fen, ply=ply, eval_depth=eval_depth, candidate_nodes=candidate_nodes)],
            engine=engine,
        )
        epd = position_key(fen)
        result = results.get(epd)
        if result is None:
            raise ValueError(f"No evaluation for FEN: {fen!r}")
        return result

    def evaluate_many(
        self,
        requests: Sequence[FenEvalRequest],
        *,
        engine: StockfishEngine | None = None,
    ) -> dict[str, PositionEval]:
        grouped = _group_requests(requests)
        if not grouped:
            return {}

        epds = list(grouped)
        memory_hits = self._memory.get_many(epds)
        durable_hits: dict[str, StoredEval] = {}
        missing_for_durable = [epd for epd in epds if epd not in memory_hits]
        store = self._require_store()
        if store is not None and missing_for_durable:
            try:
                durable_hits = store.get_many(missing_for_durable)
            except Exception:
                logger.warning("Position eval cache read failed; computing", exc_info=True)
                durable_hits = {}

        out: dict[str, PositionEval] = {}
        touch_epds: list[str] = []
        to_compute: list[_ComputeJob] = []

        stale_epds: set[str] = set()
        for epd, job in grouped.items():
            stored = memory_hits.get(epd) or durable_hits.get(epd)
            if stored is not None and stored.engine != self.engine_name:
                # Scores from another engine version are on a different scale.
                stale_epds.add(epd)
                stored = None
            if stored is None:
                to_compute.append(job)
                continue
            need_scalar = stored.eval_depth < job.eval_depth
            need_candidates = job.need_candidates and stored.candidate_nodes < job.candidate_nodes
            if not need_scalar and not need_candidates:
                result = _from_stored(stored)
                out[epd] = result
                touch_epds.append(epd)
                continue
            to_compute.append(
                _ComputeJob(
                    epd=epd,
                    fen=job.fen,
                    ply=job.ply,
                    eval_depth=job.eval_depth,
                    candidate_nodes=job.candidate_nodes,
                    need_scalar=need_scalar,
                    need_candidates=need_candidates,
                    existing=stored,
                )
            )

        if touch_epds:
            self._memory.touch(touch_epds)
            if store is not None:
                try:
                    store.touch(touch_epds)
                except Exception:
                    logger.warning("Position eval cache touch failed", exc_info=True)

        computed = self._compute_jobs(to_compute, engine=engine)
        self._adopt_local_engine(computed)
        writes: list[StoredEval] = []
        for job in to_compute:
            computed_result = computed.get(job.epd)
            if computed_result is None:
                continue
            out[job.epd] = computed_result
            stored = _to_stored(computed_result, engine=computed_result.engine or self.engine_name)
            self._memory.upsert_many([stored])
            if _should_persist(
                job.ply,
                self.max_ply,
                existing=job.existing is not None or job.epd in stale_epds,
            ):
                writes.append(stored)

        if writes and store is not None:
            try:
                store.upsert_many(writes)
                store.evict(self.capacity)
            except Exception:
                logger.warning("Position eval cache write failed", exc_info=True)
        self._memory.evict(self.capacity)
        return out

    def _adopt_local_engine(self, computed: dict[str, PositionEval]) -> None:
        """Follow the installed binary when it differs from the pinned version."""
        for result in computed.values():
            if result.engine and result.engine != self.engine_name:
                logger.warning(
                    "Installed engine is %s, expected %s; caching its scores under %s",
                    result.engine,
                    self.engine_name,
                    result.engine,
                )
                self.engine_name = result.engine
                return

    def _require_store(self) -> EvalStore | None:
        if cache_disabled():
            return None
        if self._store is not None:
            return self._store
        try:
            self._store = PostgresEvalStore(get_db_client())
        except Exception:
            logger.warning(
                "Position eval cache durable store unavailable; memory only",
                exc_info=True,
            )
            self._store = None
        return self._store

    def _compute_jobs(
        self,
        jobs: list[_ComputeJob],
        *,
        engine: StockfishEngine | None = None,
    ) -> dict[str, PositionEval]:
        if not jobs:
            return {}
        if (
            engine is None
            and self._compute_scalar is None
            and self._compute_candidates is None
            and jobs
            and _remote_eval_enabled()
        ):
            return self._compute_jobs_remote(jobs)
        if engine is not None and any(job.eval_depth != engine.depth for job in jobs):
            engine = None
        return self._compute_jobs_local(jobs, engine=engine)

    def _compute_jobs_remote(self, jobs: list[_ComputeJob]) -> dict[str, PositionEval]:
        from chess_teacher.utils.engine_worker.client import (
            EVAL_CHUNK,
            EVAL_CHUNK_MAX_BYTES,
            EVAL_CHUNK_START,
            EVAL_CHUNK_TARGET_S,
            EngineWorkerClient,
        )
        from chess_teacher.utils.engine_worker.errors import (
            EngineBuildMismatchError,
            EngineWorkerError,
            EngineWorkerUnreachableError,
        )

        client = EngineWorkerClient()
        out: dict[str, PositionEval] = {}
        start = 0
        while start < len(jobs):
            limit = self._remote_chunk or EVAL_CHUNK_START
            chunk, payload = _remote_chunk(jobs[start : start + limit], EVAL_CHUNK_MAX_BYTES)
            start += len(chunk)
            began = time.monotonic()
            body: dict[str, Any] = {"jobs": payload, "engine": self.engine_name}
            if _bulk_lane:
                body["bulk"] = True
            try:
                result = client.run("evaluate_positions", body)
            except EngineWorkerUnreachableError:
                logger.warning(
                    "Engine worker unreachable; evaluating %s positions locally",
                    len(chunk),
                )
                out.update(self._compute_jobs_local(chunk))
                continue
            except EngineWorkerError:
                raise
            elapsed_s = time.monotonic() - began
            self._remote_chunk = _next_remote_chunk(
                limit,
                len(chunk),
                elapsed_s,
                target_s=EVAL_CHUNK_TARGET_S,
                low=EVAL_CHUNK_START,
                high=EVAL_CHUNK,
            )
            if not isinstance(result, dict):
                raise RuntimeError("evaluate_positions returned an invalid body")
            remote_engine = result.get("engine")
            if remote_engine != self.engine_name:
                raise EngineBuildMismatchError(
                    f"engine worker evaluated with {remote_engine or 'an unreported engine'}, "
                    f"expected {self.engine_name}; update the engine worker image"
                )
            for item in result.get("results") or []:
                out[str(item["epd"])] = PositionEval(
                    epd=str(item["epd"]),
                    eval_white_pov=float(item["eval_white_pov"]),
                    eval_depth=int(item["eval_depth"]),
                    candidates=dict(item.get("candidates") or {}),
                    candidate_nodes=int(item["candidate_nodes"]),
                    engine=self.engine_name,
                )
            logger.info(
                "Remote eval progress %s/%s positions chunk=%s duration_s=%.1f next_chunk=%s",
                start,
                len(jobs),
                len(chunk),
                elapsed_s,
                self._remote_chunk,
            )
        return out

    def _compute_jobs_local(
        self,
        jobs: list[_ComputeJob],
        *,
        engine: StockfishEngine | None = None,
    ) -> dict[str, PositionEval]:
        if self._compute_scalar is not None or self._compute_candidates is not None:
            out: dict[str, PositionEval] = {}
            for job in jobs:
                result = self._compute_one_injected(job)
                if result is not None:
                    out[job.epd] = result
            return out

        if engine is not None:
            results = [_compute_with_engine(engine, job) for job in jobs]
        else:
            results = self._pool.compute(jobs, _compute_on_pooled_engine)
        return {result.epd: result for result in results if result is not None}

    def close(self) -> None:
        """Stop warm engines owned by this service."""
        self._pool.close()

    def _compute_one_injected(self, job: _ComputeJob) -> PositionEval | None:
        existing = job.existing
        scalar = existing.eval_white_pov if existing is not None and not job.need_scalar else None
        depth = (
            existing.eval_depth if existing is not None and not job.need_scalar else job.eval_depth
        )
        payload = existing.candidates if existing is not None and not job.need_candidates else None
        nodes = (
            existing.candidate_nodes
            if existing is not None and not job.need_candidates
            else job.candidate_nodes
        )
        if job.need_scalar:
            if self._compute_scalar is None:
                return None
            computed = self._compute_scalar(job.fen)
            if computed is None:
                return None
            scalar = computed
            depth = job.eval_depth
        if job.need_candidates:
            if self._compute_candidates is None:
                return None
            evals = self._compute_candidates(job.fen, job.candidate_nodes)
            payload = build_candidate_payload(
                evals,
                depth=job.eval_depth,
                num_nodes=job.candidate_nodes,
                engine=self.engine_name,
            )
            nodes = job.candidate_nodes
        elif payload is None:
            payload = {}
            nodes = 0
        if scalar is None or payload is None:
            return None
        return PositionEval(
            epd=job.epd,
            eval_white_pov=float(scalar),
            eval_depth=int(depth),
            candidates=payload,
            candidate_nodes=int(nodes),
            engine=self.engine_name,
        )


@dataclass(frozen=True, slots=True)
class _ComputeJob:
    epd: str
    fen: str
    ply: int | None
    eval_depth: int
    candidate_nodes: int
    need_scalar: bool = True
    need_candidates: bool = True
    existing: StoredEval | None = None


def _group_requests(requests: Sequence[FenEvalRequest]) -> dict[str, _ComputeJob]:
    """One job per EPD. Ply is the minimum seen (store if any ply <= cap)."""
    grouped: dict[str, _ComputeJob] = {}
    for request in requests:
        try:
            epd = position_key(request.fen)
        except ValueError:
            logger.warning("Invalid FEN for position eval: %s", request.fen)
            continue
        current = grouped.get(epd)
        ply = request.ply
        if current is not None:
            if ply is None:
                ply = current.ply
            elif current.ply is not None:
                ply = min(ply, current.ply)
            candidate_nodes = max(current.candidate_nodes, request.candidate_nodes)
            grouped[epd] = _ComputeJob(
                epd=epd,
                fen=current.fen,
                ply=ply,
                eval_depth=max(current.eval_depth, request.eval_depth),
                candidate_nodes=candidate_nodes,
                need_candidates=candidate_nodes > 0,
            )
        else:
            grouped[epd] = _ComputeJob(
                epd=epd,
                fen=request.fen,
                ply=ply,
                eval_depth=request.eval_depth,
                candidate_nodes=request.candidate_nodes,
                need_candidates=request.candidate_nodes > 0,
            )
    return grouped


def _should_persist(ply: int | None, max_ply: int, *, existing: bool) -> bool:
    """Insert a new row if this EPD was seen at ply <= cap (min ply of the batch)."""
    if existing:
        return True
    if ply is None:
        return False
    return ply <= max_ply


def _from_stored(row: StoredEval) -> PositionEval:
    return PositionEval(
        epd=row.epd,
        eval_white_pov=row.eval_white_pov,
        eval_depth=row.eval_depth,
        candidates=row.candidates,
        candidate_nodes=row.candidate_nodes,
        engine=row.engine,
    )


def _to_stored(result: PositionEval, *, engine: str) -> StoredEval:
    return StoredEval(
        epd=result.epd,
        engine=engine,
        eval_white_pov=result.eval_white_pov,
        eval_depth=result.eval_depth,
        candidates=result.candidates,
        candidate_nodes=result.candidate_nodes,
    )


def _remote_eval_enabled() -> bool:
    from chess_teacher.utils.engine_worker.client import engine_worker_enabled

    return engine_worker_enabled()


def _job_payload(job: _ComputeJob) -> dict[str, Any]:
    existing = job.existing
    return {
        "epd": job.epd,
        "fen": job.fen,
        "ply": job.ply,
        "eval_depth": job.eval_depth,
        "candidate_nodes": job.candidate_nodes,
        "need_scalar": job.need_scalar,
        "need_candidates": job.need_candidates,
        "existing": None
        if existing is None
        else {
            "epd": existing.epd,
            "engine": existing.engine,
            "eval_white_pov": existing.eval_white_pov,
            "eval_depth": existing.eval_depth,
            "candidates": existing.candidates,
            "candidate_nodes": existing.candidate_nodes,
        },
    }


def _remote_chunk(
    jobs: Sequence[_ComputeJob],
    max_bytes: int,
) -> tuple[list[_ComputeJob], list[dict[str, Any]]]:
    """Longest prefix of ``jobs`` whose encoded payload fits ``max_bytes``."""
    payload: list[dict[str, Any]] = []
    size = 0
    for job in jobs:
        item = _job_payload(job)
        size += len(json.dumps(item)) + 2
        if payload and size > max_bytes:
            break
        payload.append(item)
    return list(jobs[: len(payload)]), payload


def _next_remote_chunk(
    current: int,
    done: int,
    elapsed_s: float,
    *,
    target_s: float,
    low: int,
    high: int,
) -> int:
    """Size the next chunk for about ``target_s`` of work, at most doubling."""
    if done < current and elapsed_s <= target_s:
        return current
    fitted = int(done * target_s / max(elapsed_s, 0.001))
    return max(low, min(high, current * 2, fitted))


def _compute_on_pooled_engine(engine: StockfishEngine, job: _ComputeJob) -> PositionEval | None:
    if engine.depth != job.eval_depth:
        engine.set_depth(job.eval_depth)
    try:
        return _compute_with_engine(engine, job)
    except Exception as exc:
        raise RuntimeError(
            f"Stockfish evaluation failed for FEN {job.fen!r}: {str(exc) or type(exc).__name__}"
        ) from exc


def _compute_with_engine(engine: StockfishEngine, job: _ComputeJob) -> PositionEval | None:
    engine_name = getattr(engine, "engine_name", DEFAULT_ENGINE_NAME)
    existing = job.existing
    need_scalar = job.need_scalar
    need_candidates = job.need_candidates
    if existing is not None and existing.engine != engine_name:
        existing = None
        need_scalar = True
        need_candidates = job.candidate_nodes > 0
    scalar = existing.eval_white_pov if existing is not None and not need_scalar else None
    depth = existing.eval_depth if existing is not None and not need_scalar else job.eval_depth
    payload = existing.candidates if existing is not None and not need_candidates else None
    nodes = (
        existing.candidate_nodes
        if existing is not None and not need_candidates
        else job.candidate_nodes
    )
    if need_scalar:
        computed = engine.evaluate_white_pov_pawns(job.fen)
        if computed is None:
            return None
        scalar = computed
        depth = job.eval_depth
    if need_candidates:
        evals = engine.evaluate_all_legal_moves_white_pov(job.fen, num_nodes=job.candidate_nodes)
        payload = build_candidate_payload(
            evals, depth=job.eval_depth, num_nodes=job.candidate_nodes, engine=engine_name
        )
        nodes = job.candidate_nodes
    elif payload is None:
        payload = {}
        nodes = 0
    if scalar is None or payload is None:
        return None
    return PositionEval(
        epd=job.epd,
        eval_white_pov=float(scalar),
        eval_depth=int(depth),
        candidates=payload,
        candidate_nodes=int(nodes),
        engine=engine_name,
    )


def _default_workers() -> int:
    return stockfish_worker_count()


def get_position_eval_service() -> PositionEvalService:
    global _service
    with _service_lock:
        if _service is not _UNSET and _service is not None:
            return _service  # type: ignore[return-value]
        _service = PositionEvalService(n_workers=_default_workers())
        return _service


def close_position_eval_engines() -> None:
    """Release warm engines before other heavy work, such as training, starts."""
    with _service_lock:
        service = _service
    if isinstance(service, PositionEvalService):
        service.close()


@contextmanager
def bulk_eval_lane() -> Iterator[None]:
    """Send this process's remote evals to the worker's separate bulk lane."""
    global _bulk_lane
    previous, _bulk_lane = _bulk_lane, True
    try:
        yield
    finally:
        _bulk_lane = previous


def reset_position_eval_service_for_tests(service: PositionEvalService | None = None) -> None:
    global _service
    previous = _service
    _service = service if service is not None else _UNSET
    if isinstance(previous, PositionEvalService) and previous is not service:
        previous.close()
