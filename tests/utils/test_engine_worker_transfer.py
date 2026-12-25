"""Presigned download helper caches a repeated URL."""

from __future__ import annotations

from pathlib import Path

from chess_teacher.utils.engine_worker import transfer


def test_download_url_reuses_a_cached_body(tmp_path: Path, monkeypatch) -> None:
    transfer._DOWNLOAD_CACHE.clear()
    calls = {"n": 0}

    class _Response:
        def read(self) -> bytes:
            return b"batch-bytes"

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_urlopen(request: object, timeout: float = 120.0) -> _Response:
        del request, timeout
        calls["n"] += 1
        return _Response()

    monkeypatch.setattr(transfer.urllib.request, "urlopen", fake_urlopen)
    first = tmp_path / "a.batch"
    second = tmp_path / "b.batch"
    transfer.download_url("https://example.test/eval.batch", first)
    transfer.download_url("https://example.test/eval.batch", second)
    assert first.read_bytes() == b"batch-bytes"
    assert second.read_bytes() == b"batch-bytes"
    assert calls["n"] == 1
    transfer._DOWNLOAD_CACHE.clear()
