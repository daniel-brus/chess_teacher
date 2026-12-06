"""Download and upload bytes for presigned URLs. Stdlib only."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from chess_teacher.utils.engine_worker.errors import EngineWorkerUnreachableError


def require_http_url(url: str) -> str:
    """Reject file: and other schemes before urlopen."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise EngineWorkerUnreachableError("refusing a non-http URL")
    return url


def download_url(url: str, dest: Path, *, timeout: float = 120.0) -> None:
    request = urllib.request.Request(require_http_url(url), method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            dest.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise EngineWorkerUnreachableError(f"download failed: {exc}") from exc


def upload_put(url: str, data: bytes, *, timeout: float = 120.0) -> None:
    """PUT raw bytes. Do not add a Content-Type: the signature did not include one."""
    request = urllib.request.Request(require_http_url(url), data=data, method="PUT")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise EngineWorkerUnreachableError(f"upload failed: {exc}") from exc
