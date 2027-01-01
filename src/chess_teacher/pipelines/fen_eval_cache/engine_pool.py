"""Warm Stockfish engines for repeated eval batches.

Each engine is its own OS process, driven by a thread that mostly waits on a
pipe. Threads keep the engines direct children of the owner, so killing the
owner closes their stdin and they exit too.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from chess_teacher.utils.chess_utils import StockfishEngine
from chess_teacher.utils.process_utils import WorkerSafeLogger

DEFAULT_IDLE_S = 120.0
# Long enough to keep neighbouring positions of one game on the same engine.
_MAX_SLICE = 80

_logger = WorkerSafeLogger(__name__)


def work_batches[T](jobs: Sequence[T], workers: int) -> list[list[T]]:
    """Split jobs into contiguous slices so an idle engine can take more work."""
    if not jobs:
        return []
    if workers <= 1 or len(jobs) == 1:
        return [list(jobs)]
    target = workers * 4
    size = min(_MAX_SLICE, max(1, (len(jobs) + target - 1) // target))
    return [list(jobs[index : index + size]) for index in range(0, len(jobs), size)]


class EvalEnginePool:
    """At most ``workers`` engines, shared by every caller of this pool."""

    def __init__(
        self,
        workers: int,
        stockfish_path: str | None = None,
        *,
        depth: int = 10,
        idle_s: float = DEFAULT_IDLE_S,
        engine_factory: Callable[[], StockfishEngine] | None = None,
    ) -> None:
        self.workers = max(1, workers)
        self.idle_s = idle_s
        self._factory = engine_factory or (
            lambda: StockfishEngine(depth=depth, path=stockfish_path)
        )
        self._cond = threading.Condition()
        self._idle: list[StockfishEngine] = []
        self._leased = 0
        self._generation = 0
        self._timer: threading.Timer | None = None

    @property
    def engine_count(self) -> int:
        with self._cond:
            return len(self._idle) + self._leased

    def compute[T, R](
        self,
        jobs: Sequence[T],
        compute_one: Callable[[StockfishEngine, T], R],
    ) -> list[R]:
        """Run ``compute_one`` for every job. Results keep the input order."""
        batches = work_batches(jobs, self.workers)
        if not batches:
            return []
        pending = deque(enumerate(batches))
        done: list[list[R]] = [[] for _ in batches]
        lock = threading.Lock()
        failed = threading.Event()

        def drain() -> None:
            try:
                while not failed.is_set():
                    with lock:
                        if not pending:
                            return
                        index, batch = pending.popleft()
                    done[index] = self._run_batch(batch, compute_one)
            except BaseException:
                failed.set()
                raise

        threads = min(self.workers, len(batches))
        if threads == 1:
            drain()
        else:
            with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="eval") as executor:
                futures = [executor.submit(drain) for _ in range(threads)]
                for future in futures:
                    future.result()
        return [result for batch in done for result in batch]

    def close(self) -> None:
        """Stop idle engines now and busy ones when their slice ends."""
        with self._cond:
            self._generation += 1
            self._cancel_timer()
            engines, self._idle = self._idle, []
        for engine in engines:
            _stop(engine)

    def _run_batch[T, R](
        self,
        batch: list[T],
        compute_one: Callable[[StockfishEngine, T], R],
    ) -> list[R]:
        engine, generation = self._acquire()
        try:
            out: list[R] = []
            for job in batch:
                if engine is None:
                    engine = self._start()
                try:
                    out.append(compute_one(engine, job))
                except Exception:
                    _logger.warning("Stockfish engine failed; retrying on a new one", exc_info=True)
                    broken, engine = engine, None
                    broken.kill()
                    engine = self._start()
                    try:
                        out.append(compute_one(engine, job))
                    except BaseException:
                        broken, engine = engine, None
                        broken.kill()
                        raise
            return out
        except BaseException:
            if engine is not None:
                broken, engine = engine, None
                broken.kill()
            raise
        finally:
            self._release(engine, generation)

    def _start(self) -> StockfishEngine:
        engine = self._factory()
        engine.__enter__()
        return engine

    def _acquire(self) -> tuple[StockfishEngine | None, int]:
        with self._cond:
            while self._leased >= self.workers:
                self._cond.wait()
            self._leased += 1
            self._cancel_timer()
            engine = self._idle.pop() if self._idle else None
            return engine, self._generation

    def _release(self, engine: StockfishEngine | None, generation: int) -> None:
        stale: StockfishEngine | None = None
        with self._cond:
            self._leased -= 1
            if engine is not None:
                if generation == self._generation:
                    self._idle.append(engine)
                else:
                    stale = engine
            if self._leased == 0 and self._idle:
                self._cancel_timer()
                self._timer = threading.Timer(self.idle_s, self._expire)
                self._timer.daemon = True
                self._timer.start()
            self._cond.notify()
        if stale is not None:
            _stop(stale)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _expire(self) -> None:
        with self._cond:
            if self._leased or self._timer is not threading.current_thread():
                return
            self._timer = None
            engines, self._idle = self._idle, []
        _logger.info("Stopping %s idle Stockfish engine(s)", len(engines))
        for engine in engines:
            _stop(engine)


def _stop(engine: StockfishEngine) -> None:
    # StockfishEngine.__exit__ kills an engine that does not quit in time.
    try:
        engine.__exit__(None, None, None)
    except Exception:
        _logger.warning("Stockfish engine did not stop cleanly", exc_info=True)
