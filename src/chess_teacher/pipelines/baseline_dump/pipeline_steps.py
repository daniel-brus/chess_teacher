"""Dump ingestion steps: download the monthly file, then stage sampled games."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

import requests

from chess_teacher.pipelines.baseline_dump.ingest import (
    ensure_dump_account,
    lichess_record_from_sample,
)
from chess_teacher.pipelines.neural_network.lichess_dump_sample import sample_lichess_dump
from chess_teacher.pipelines.neural_network.rating_bands import convert_lichess_rating
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.files.file_utils import FileType
from chess_teacher.utils.files.file_writer import FileWriterFactory
from chess_teacher.utils.general_utils import build_daily_key
from chess_teacher.utils.object_storage.base import ObjectStorage
from chess_teacher.utils.object_storage.factory import get_raw_storage
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext, PipelineStep

DUMP_PATH_EXTRA = "dump_path"
DUMP_ACCOUNT_EXTRA = "dump_account"
DUMP_GAME_COUNT_EXTRA = "dump_game_count"

_LICHESS_DUMP_URL = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
)
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")


def download_month_dump(month: str, download_dir: Path) -> Path:
    """Download one monthly Lichess rated dump, or reuse a file already saved."""
    if _MONTH_RE.fullmatch(month) is None:
        raise ValueError("month must look like YYYY-MM")
    download_dir.mkdir(parents=True, exist_ok=True)
    target = download_dir / f"lichess_db_standard_rated_{month}.pgn.zst"
    if not target.is_file():
        url = _LICHESS_DUMP_URL.format(month=month)
        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return target


class DownloadLichessDumpStep(PipelineStep):
    """Download the monthly dump, or reuse the file already on disk."""

    def __init__(self, *, month: str, download_dir: Path) -> None:
        super().__init__(name="DownloadLichessDump")
        self.month = month
        self.download_dir = download_dir

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        del db_client
        path = download_month_dump(self.month, self.download_dir)
        context.extras[DUMP_PATH_EXTRA] = path
        self.logger.info("[%s] Dump ready path=%s", self.name, path)


class WriteDumpIngestFilesStep(PipelineStep):
    """Sample one bucket and write Lichess JSONL into the ingested folder."""

    def __init__(
        self,
        *,
        speed: str,
        bucket: str,
        seed: int = 0,
        storage: ObjectStorage | None = None,
    ) -> None:
        super().__init__(name="WriteDumpIngestFiles")
        self.speed = speed
        self.bucket = bucket
        self.seed = seed
        self._storage = storage

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        dump_path = context.extras.get(DUMP_PATH_EXTRA)
        if not isinstance(dump_path, Path):
            raise ValueError("WriteDumpIngestFiles requires a downloaded dump path")
        sample = sample_lichess_dump(
            dump_path,
            speed=self.speed,
            bucket=self.bucket,
            convert_rating=lambda rating, game_speed: round(
                convert_lichess_rating(rating, game_speed)
            ),
            seed=self.seed,
        )
        context.extras[DUMP_GAME_COUNT_EXTRA] = len(sample.records)
        account = ensure_dump_account(db_client, speed=self.speed, bucket=self.bucket)
        if not sample.records:
            self.logger.info(
                "[%s] No sampled games speed=%s bucket=%s",
                self.name,
                self.speed,
                self.bucket,
            )
            return
        context.extras[DUMP_ACCOUNT_EXTRA] = account
        storage = self._storage if self._storage is not None else get_raw_storage()
        prefix = build_daily_key(ObjectStorage.resolve_key("ingested", account.account_id))
        output_key = ObjectStorage.resolve_key(prefix, f"Lichess_{uuid4().hex}.jsonl")
        records = [lichess_record_from_sample(record) for record in sample.records]
        FileWriterFactory.get_writer(FileType.JSONL, logger=self.logger).write(
            records, output_key, storage
        )
        self.logger.info(
            "[%s] Wrote games=%s account=%s key=%s",
            self.name,
            len(records),
            account.account_id,
            output_key,
        )
