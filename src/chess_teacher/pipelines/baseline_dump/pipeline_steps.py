"""Dump ingestion steps: stream-sample the monthly file, then load raw games."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import IO
from uuid import uuid4

import requests

from chess_teacher.pipelines.baseline_dump.ingest import (
    ensure_dump_account,
    lichess_record_from_sample,
)
from chess_teacher.pipelines.baseline_dump.lichess_dump_sample import sample_lichess_chains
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
    url = _LICHESS_DUMP_URL.format(month=month)
    logger.info("Dump stream start url=%s", url)
    response = requests.get(
        url,
        timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
        stream=True,
    )
    response.raise_for_status()
    content_length = _response_content_length(response)
    logger.info(
        "Dump stream connected url=%s status=%s bytes=%s",
        url,
        getattr(response, "status_code", "unknown"),
        content_length if content_length is not None else "unknown",
    )
    process = subprocess.Popen(
        _zstd_stdin_command(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
    )
    stdin = process.stdin
    stdout = process.stdout
    if stdin is None or stdout is None:
        process.kill()
        response.close()
        raise RuntimeError("failed to open zstd pipes")

    pump_error: list[BaseException] = []

    def _pump() -> None:
        try:
            for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                if chunk:
                    stdin.write(chunk)
        except BaseException as exc:
            pump_error.append(exc)
        finally:
            try:
                stdin.close()
            except OSError:
                pass

    pump = threading.Thread(target=_pump, name="lichess-dump-pump", daemon=True)
    pump.start()
    text_stdout = _text_wrapper(stdout)
    try:
        yield text_stdout
    finally:
        text_stdout.close()
        pump.join()
        stderr_text = ""
        if process.stderr is not None:
            stderr_text = process.stderr.read().decode("utf-8", errors="replace")
            process.stderr.close()
        return_code = process.wait()
        response.close()
        if pump_error:
            raise RuntimeError(f"failed to stream {url}") from pump_error[0]
        if return_code != 0:
            detail = stderr_text.strip() or f"exit {return_code}"
            raise RuntimeError(f"failed to decompress {url}: {detail}")


def _text_wrapper(raw: IO[bytes]) -> IO[str]:
    return io.TextIOWrapper(raw, encoding="utf-8")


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
        storage: ObjectStorage | None = None,
    ) -> None:
        super().__init__(name="StreamSampleDump")
        self.month = month
        self.chains = tuple(chains)
        self.seed = seed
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
                source_name=source_name,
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
