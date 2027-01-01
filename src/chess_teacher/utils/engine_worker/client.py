"""JSON-over-HTTP client for the laptop engine worker.

Stdlib only. This package must not import TensorFlow, Stockfish, pipelines, or bots.
An empty ``ENGINE_WORKER_URL`` means the caller keeps today's local child.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any

from chess_teacher.utils.engine_worker.errors import (
    EngineBuildMismatchError,
    EngineWorkerBusyError,
    EngineWorkerRejectedError,
    EngineWorkerUnreachableError,
)
from chess_teacher.utils.engine_worker.transfer import require_http_url
from chess_teacher.utils.env_utils import get_optional_env_variable
from chess_teacher.utils.logging import get_logger

logger = get_logger()

ENGINE_WORKER_URL_ENV = "ENGINE_WORKER_URL"
ENGINE_WORKER_TOKEN_ENV = "ENGINE_WORKER_TOKEN"
_PACKAGE = "chess-teacher"

HEALTH_TIMEOUT_S = 3.0
PLAY_TIMEOUT_S = 30.0
# Keras can stall a job poll past the 3 s health timeout.
POLL_TIMEOUT_S = 30.0
POLL_INTERVAL_S = 15.0
# Eval chunks take seconds to a few minutes, and the caller waits on each one.
EVAL_POLL_INTERVAL_S = 5.0
POLL_TIMEOUT_RETRIES = 3
EVALUATE_DEADLINE_S = 30 * 60
TRAIN_DEADLINE_S = 6 * 60 * 60
PRESIGN_TTL_S = 8 * 60 * 60
# Eval chunks start small and grow toward this cap while they stay quick,
# so a slow or older worker keeps well inside EVALUATE_DEADLINE_S.
EVAL_CHUNK = 2000
EVAL_CHUNK_START = 200
EVAL_CHUNK_TARGET_S = 120.0
# Stay under the worker's 2 MB control-body limit, including on older workers.
EVAL_CHUNK_MAX_BYTES = 1_500_000

_PLAY_OPS = frozenset({"load_model", "choose_move", "unload_model"})
_TRAIN_OPS = frozenset({"fit", "score", "score_weights"})


def build_id() -> str:
    """Version baked into this install. The same string is in the image."""
    try:
        return package_version(_PACKAGE)
    except PackageNotFoundError:
        return "unknown"


def engine_worker_url() -> str:
    return get_optional_env_variable(ENGINE_WORKER_URL_ENV).strip().rstrip("/")


def engine_worker_enabled() -> bool:
    return bool(engine_worker_url())


def _token() -> str:
    token = get_optional_env_variable(ENGINE_WORKER_TOKEN_ENV).strip()
    if not token:
        raise EngineWorkerUnreachableError("ENGINE_WORKER_TOKEN is empty")
    return token


class EngineWorkerClient:
    """One VPS-side handle. Play calls are synchronous. Long ops are submit plus poll."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        *,
        sleep: Any = time.sleep,
        monotonic: Any = time.monotonic,
    ) -> None:
        self._base = (base_url if base_url is not None else engine_worker_url()).rstrip("/")
        self._token = token if token is not None else _token()
        self._sleep = sleep
        self._monotonic = monotonic

    def health(self) -> dict[str, Any]:
        body = self._request("GET", "/health", timeout=HEALTH_TIMEOUT_S)
        if not isinstance(body, dict):
            raise EngineWorkerRejectedError("health returned an invalid body")
        logger.info(
            "Engine worker health build_id=%s direct_inputs=%s local_build_id=%s",
            body.get("build_id") or "unknown",
            bool(body.get("direct_inputs")),
            build_id(),
        )
        return body

    def assert_same_build(self) -> None:
        """Refuse a fit or score when the laptop image is not this build."""
        local = build_id()
        remote = str(self.health().get("build_id") or "")
        if not local or local == "unknown" or not remote or remote == "unknown" or local != remote:
            raise EngineBuildMismatchError(
                f"engine worker build_id={remote!r} does not match local {local!r}"
            )

    def submit(
        self,
        op: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if (
            op in _TRAIN_OPS
            and not payload.get("batch_contract")
            and not payload.get("direct_inputs")
        ):
            self.assert_same_build()
        body = self._request(
            "POST",
            "/jobs",
            payload={"op": op, "payload": payload, "idempotency_key": idempotency_key},
            # A large eval chunk can need longer than the health probe.
            timeout=POLL_TIMEOUT_S if op == "evaluate_positions" else HEALTH_TIMEOUT_S,
        )
        if not isinstance(body, dict) or not body.get("job_id"):
            raise EngineWorkerRejectedError(f"{op} did not return a job id")
        return body

    def job(self, job_id: str, *, after: int = 0) -> dict[str, Any]:
        path = f"/jobs/{job_id}"
        if after > 0:
            path = f"{path}?after={after}"
        body = self._request("GET", path, timeout=POLL_TIMEOUT_S)
        if not isinstance(body, dict):
            raise EngineWorkerRejectedError("job poll returned an invalid body")
        return body

    def wait(
        self,
        job_id: str,
        *,
        deadline_s: float,
        poll_interval_s: float = POLL_INTERVAL_S,
    ) -> Any:
        """Poll until the job finishes. A lost job or a deadline is unreachable."""
        deadline = self._monotonic() + deadline_s
        cursor = 0
        timeout_streak = 0
        while True:
            try:
                current = self.job(job_id, after=cursor)
            except EngineWorkerUnreachableError as exc:
                if not _transient_poll_timeout(exc) or timeout_streak >= POLL_TIMEOUT_RETRIES:
                    raise
                timeout_streak += 1
                logger.warning(
                    "engine job %s poll timed out (%s); retry %s/%s",
                    job_id,
                    exc,
                    timeout_streak,
                    POLL_TIMEOUT_RETRIES,
                )
                if self._monotonic() >= deadline:
                    raise EngineWorkerUnreachableError(
                        f"job {job_id} exceeded {deadline_s:.0f}s"
                    ) from exc
                self._sleep(min(POLL_INTERVAL_S, max(0.0, deadline - self._monotonic())))
                continue
            except EngineWorkerRejectedError as exc:
                if "unknown job" in str(exc):
                    raise EngineWorkerUnreachableError(f"job {job_id} is gone") from exc
                raise
            timeout_streak = 0
            cursor = _emit_engine_logs(current.get("logs"), cursor, current.get("log_next"))
            state = current.get("state")
            if state == "succeeded":
                return current.get("result")
            if state == "failed":
                raise EngineWorkerRejectedError(str(current.get("error") or job_id))
            if self._monotonic() >= deadline:
                raise EngineWorkerUnreachableError(f"job {job_id} exceeded {deadline_s:.0f}s")
            self._sleep(min(poll_interval_s, max(0.0, deadline - self._monotonic())))

    def run(self, op: str, payload: dict[str, Any], *, idempotency_key: str | None = None) -> Any:
        submitted = self.submit(op, payload, idempotency_key=idempotency_key)
        job_id = str(submitted["job_id"])
        if op == "evaluate_positions":
            return self.wait(
                job_id, deadline_s=EVALUATE_DEADLINE_S, poll_interval_s=EVAL_POLL_INTERVAL_S
            )
        return self.wait(job_id, deadline_s=TRAIN_DEADLINE_S)

    def put_input(self, job_id: str, name: str, data: bytes) -> None:
        self._request_bytes(
            "POST",
            f"/jobs/{job_id}/inputs/{name}",
            data=data,
            timeout=600.0,
            content_type="application/octet-stream",
        )

    def start(self, job_id: str) -> None:
        self._request("POST", f"/jobs/{job_id}/start", payload={}, timeout=POLL_TIMEOUT_S)

    def model_bytes(self, job_id: str) -> bytes:
        raw = self._request_bytes("GET", f"/jobs/{job_id}/model", timeout=600.0)
        if not raw:
            raise EngineWorkerRejectedError("fitted model was empty")
        return raw

    def load_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = self._play("load_model", payload)
        if not isinstance(body, dict):
            raise EngineWorkerRejectedError("load_model returned an invalid body")
        return body

    def choose_move(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = self._play("choose_move", payload)
        if not isinstance(body, dict):
            raise EngineWorkerRejectedError("choose_move returned an invalid body")
        return body

    def unload_model(self) -> None:
        self._play("unload_model", {})

    def _play(self, op: str, payload: dict[str, Any]) -> Any:
        return self._request(
            "POST",
            "/play",
            payload={"op": op, "payload": payload},
            timeout=PLAY_TIMEOUT_S,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout: float,
    ) -> Any:
        if not self._base:
            raise EngineWorkerUnreachableError("ENGINE_WORKER_URL is empty")
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            require_http_url(f"{self._base}{path}"),
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/json",
                **({} if data is None else {"Content-Type": "application/json"}),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401:
                raise EngineWorkerRejectedError("engine worker rejected the token") from exc
            if exc.code == 409:
                raise EngineWorkerBusyError(detail or "engine is busy") from exc
            if exc.code in {404, 408, 502, 503, 504}:
                raise EngineWorkerUnreachableError(detail or f"HTTP {exc.code}") from exc
            raise EngineWorkerRejectedError(detail or f"HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EngineWorkerUnreachableError(str(exc)) from exc
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise EngineWorkerRejectedError("engine worker returned invalid JSON") from exc

    def _request_bytes(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        timeout: float,
        content_type: str | None = None,
    ) -> bytes:
        if not self._base:
            raise EngineWorkerUnreachableError("ENGINE_WORKER_URL is empty")
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/octet-stream",
        }
        if content_type is not None:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(
            require_http_url(f"{self._base}{path}"),
            data=data,
            method=method,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401:
                raise EngineWorkerRejectedError("engine worker rejected the token") from exc
            if exc.code in {404, 408, 502, 503, 504}:
                raise EngineWorkerUnreachableError(detail or f"HTTP {exc.code}") from exc
            raise EngineWorkerRejectedError(detail or f"HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EngineWorkerUnreachableError(str(exc)) from exc


def _transient_poll_timeout(exc: EngineWorkerUnreachableError) -> bool:
    """Retry a poll timeout. Fail immediately when the job is missing or the connect is refused."""
    text = str(exc).lower()
    if "unknown job" in text or "is gone" in text:
        return False
    return "timed out" in text or "timeout" in text


def _emit_engine_logs(lines: object, cursor: int, log_next: object) -> int:
    if isinstance(lines, list):
        for line in lines:
            if isinstance(line, str) and line:
                logger.info("engine %s", line)
    if isinstance(log_next, int) and not isinstance(log_next, bool) and log_next >= cursor:
        return log_next
    return cursor


def client_or_none() -> EngineWorkerClient | None:
    if not engine_worker_enabled():
        return None
    return EngineWorkerClient()
