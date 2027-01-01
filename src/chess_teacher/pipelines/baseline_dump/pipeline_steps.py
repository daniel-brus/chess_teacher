"""Dump ingestion steps: stream-sample the monthly file, then load raw games."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import IO, cast
from uuid import uuid4

import requests

from chess_teacher.pipelines.baseline_dump.ingest import (
    ensure_dump_account,
    lichess_record_from_sample,
)
from chess_teacher.pipelines.baseline_dump.lichess_dump_sample import (
    DEFAULT_RECORDS_PER_BUCKET_CAP,
    default_sample_workers,
    sample_lichess_chains,
)
from chess_teacher.pipelines.baseline_dump.zstd_frames import pop_complete_zstd_frame
from chess_teacher.utils.chess_utils.rating_bands import convert_lichess_rating
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.files.file_utils import FileType
from chess_teacher.utils.files.file_writer import FileWriterFactory
from chess_teacher.utils.general_utils import build_daily_key
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.object_storage.base import ObjectStorage
from chess_teacher.utils.object_storage.factory import get_raw_storage
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext, PipelineStep

DUMP_SAMPLES_EXTRA = "dump_samples"

_LICHESS_DUMP_URL = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
)
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_CONNECT_TIMEOUT_S = 30
_READ_TIMEOUT_S = 300
_STREAM_RECONNECTS = 5

logger = get_logger()


def dump_chain_key(speed: str, bucket: str) -> str:
    return f"{speed}:{bucket}"


def validate_dump_month(month: str) -> None:
    if _MONTH_RE.fullmatch(month) is None:
        raise ValueError("month must look like YYYY-MM")


def _zstd_stdin_command() -> list[str]:
    zstd = shutil.which("zstd")
    if zstd is not None:
        return [zstd, "-dc"]
    pzstd = shutil.which("pzstd")
    if pzstd is not None:
        return [pzstd, "-dc"]
    raise FileNotFoundError("zstd or pzstd is required to read a .zst dump")


@contextmanager
def open_month_dump_text(month: str) -> Iterator[IO[str]]:
    """Stream one monthly dump from Lichess and decompress it without saving the file."""
    validate_dump_month(month)
    stream = _DumpMonthTextStream(month)
    try:
        yield cast(IO[str], stream)
    finally:
        stream.close()


class _DumpMonthTextStream:
    """Decompress a monthly dump frame by frame and resume after a dropped connection."""

    def __init__(self, month: str) -> None:
        self._url = _LICHESS_DUMP_URL.format(month=month)
        self._compressed = bytearray()
        self._text = ""
        self._text_pos = 0
        self._next_frame_offset = 0
        self._response: requests.Response | None = None
        self._chunks: Iterator[bytes] | None = None
        self._eof = False
        self._closed = False
        logger.info("Dump stream start url=%s", self._url)
        self._connect(offset=0)

    def __iter__(self) -> Iterator[str]:
        while True:
            line = self.readline()
            if line == "":
                return
            yield line

    def read(self, size: int | None = -1) -> str:
        if size is None or size < 0:
            parts: list[str] = []
            unread = self._unread_text()
            if unread:
                parts.append(unread)
            self._text = ""
            self._text_pos = 0
            while self._fill_text():
                parts.append(self._unread_text())
                self._text = ""
                self._text_pos = 0
            return "".join(parts)
        while self._unread_len() < size and self._fill_text():
            pass
        end = min(len(self._text), self._text_pos + size)
        return self._take_until(end)

    def readline(self, size: int | None = -1) -> str:
        limit = None if size is None or size < 0 else size
        while True:
            newline = self._text.find("\n", self._text_pos)
            if newline >= 0:
                end = newline + 1
                if limit is not None:
                    end = min(end, self._text_pos + limit)
                return self._take_until(end)
            if limit is not None and self._unread_len() >= limit:
                return self._take_until(self._text_pos + limit)
            if not self._fill_text():
                end = (
                    len(self._text)
                    if limit is None
                    else min(len(self._text), self._text_pos + limit)
                )
                return self._take_until(end)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_response()

    def _fill_text(self) -> bool:
        if self._eof:
            return False
        while True:
            frame = self._next_frame()
            if frame is None:
                self._eof = True
                if self._compressed:
                    raise RuntimeError(f"truncated zstd dump from {self._url}")
                return False
            decoded = _decompress_zstd_frame(frame)
            if decoded:
                self._append_text(decoded)
                return True

    def _next_frame(self) -> bytes | None:
        while True:
            frame = pop_complete_zstd_frame(self._compressed)
            if frame is not None:
                self._next_frame_offset += len(frame)
                return frame
            chunk = self._read_compressed_chunk()
            if chunk is None:
                return None
            self._compressed.extend(chunk)

    def _read_compressed_chunk(self) -> bytes | None:
        reconnects = 0
        while True:
            if self._chunks is None:
                self._connect(offset=self._next_frame_offset)
            assert self._chunks is not None
            try:
                chunk = next(self._chunks)
            except StopIteration:
                self._close_response()
                return None
            except (requests.RequestException, OSError) as exc:
                reconnects += 1
                if reconnects > _STREAM_RECONNECTS:
                    raise RuntimeError(f"failed to stream {self._url}") from exc
                logger.warning(
                    "Dump stream reconnect url=%s offset=%s attempt=%s reason=%s",
                    self._url,
                    self._next_frame_offset,
                    reconnects,
                    exc,
                )
                self._compressed.clear()
                self._close_response()
                continue
            if chunk:
                return chunk

    def _connect(self, *, offset: int) -> None:
        headers = {"Range": f"bytes={offset}-"} if offset else None
        response = requests.get(
            self._url,
            headers=headers,
            timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
            stream=True,
        )
        response.raise_for_status()
        status = getattr(response, "status_code", 200)
        if offset and status == 200:
            response.close()
            raise RuntimeError(f"dump server ignored range resume for {self._url}")
        content_length = _response_content_length(response)
        logger.info(
            "Dump stream connected url=%s status=%s offset=%s bytes=%s",
            self._url,
            status,
            offset,
            content_length if content_length is not None else "unknown",
        )
        self._response = response
        self._chunks = response.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES)

    def _close_response(self) -> None:
        if self._response is not None:
            self._response.close()
        self._response = None
        self._chunks = None

    def _unread_len(self) -> int:
        return len(self._text) - self._text_pos

    def _unread_text(self) -> str:
        if self._text_pos == 0:
            return self._text
        return self._text[self._text_pos :]

    def _append_text(self, decoded: str) -> None:
        if self._text_pos:
            self._text = self._text[self._text_pos :]
            self._text_pos = 0
        self._text += decoded

    def _take_until(self, end: int) -> str:
        out = self._text[self._text_pos : end]
        self._text_pos = end
        if self._text_pos >= len(self._text):
            self._text = ""
            self._text_pos = 0
        elif self._text_pos >= 1_048_576:
            self._text = self._text[self._text_pos :]
            self._text_pos = 0
        return out


def _decompress_zstd_frame(frame: bytes) -> str:
    magic = int.from_bytes(frame[:4], "little")
    if 0x184D2A50 <= magic <= 0x184D2A5F:
        return ""
    completed = subprocess.run(
        _zstd_stdin_command(),
        input=frame,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip() or (
            f"exit {completed.returncode}"
        )
        raise RuntimeError(f"failed to decompress dump frame: {detail}")
    return completed.stdout.decode("utf-8")


def _response_content_length(response: object) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


class StreamSampleDumpStep(PipelineStep):
    """Stream the monthly dump once and write each requested bucket's JSONL."""

    def __init__(
        self,
        *,
        month: str,
        chains: Sequence[tuple[str, str]],
        seed: int = 0,
        records_cap: int = DEFAULT_RECORDS_PER_BUCKET_CAP,
        storage: ObjectStorage | None = None,
    ) -> None:
        super().__init__(name="StreamSampleDump")
        self.month = month
        self.chains = tuple(chains)
        self.seed = seed
        self.records_cap = records_cap
        self._storage = storage

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        validate_dump_month(self.month)
        source_name = _LICHESS_DUMP_URL.format(month=self.month)
        chain_label = ",".join(f"{speed}:{bucket}" for speed, bucket in self.chains)
        self.logger.info(
            "[%s] Streaming month=%s chains=%s seed=%s",
            self.name,
            self.month,
            chain_label,
            self.seed,
        )
        with open_month_dump_text(self.month) as stream:
            samples = sample_lichess_chains(
                stream,
                chains=self.chains,
                convert_rating=lambda rating, game_speed: round(
                    convert_lichess_rating(rating, game_speed)
                ),
                seed=self.seed,
                records_cap=self.records_cap,
                source_name=source_name,
                workers=default_sample_workers(),
            )

        storage = self._storage if self._storage is not None else get_raw_storage()
        written: list[str] = []
        results: dict[str, dict[str, object]] = {}
        try:
            for speed, bucket in self.chains:
                sample = samples[(speed, bucket)]
                key = dump_chain_key(speed, bucket)
                if not sample.records:
                    self.logger.info(
                        "[%s] No sampled games speed=%s bucket=%s",
                        self.name,
                        speed,
                        bucket,
                    )
                    results[key] = {
                        "speed": speed,
                        "bucket": bucket,
                        "games": 0,
                        "account_id": "",
                        "key": "",
                    }
                    continue
                account = ensure_dump_account(db_client, speed=speed, bucket=bucket)
                prefix = build_daily_key(ObjectStorage.resolve_key("ingested", account.account_id))
                output_key = ObjectStorage.resolve_key(prefix, f"Lichess_{uuid4().hex}.jsonl")
                records = [lichess_record_from_sample(record) for record in sample.records]
                FileWriterFactory.get_writer(FileType.JSONL, logger=self.logger).write(
                    records, output_key, storage
                )
                written.append(output_key)
                results[key] = {
                    "speed": speed,
                    "bucket": bucket,
                    "games": len(sample.records),
                    "account_id": account.account_id,
                    "key": output_key,
                }
                self.logger.info(
                    "[%s] Wrote games=%s account=%s key=%s",
                    self.name,
                    len(records),
                    account.account_id,
                    output_key,
                )
        except Exception:
            if written:
                storage.delete_keys(written, missing_ok=True)
            raise
        context.extras[DUMP_SAMPLES_EXTRA] = results
