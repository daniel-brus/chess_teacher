"""Dump ingestion steps: download the monthly file, then write raw games."""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl
import requests

from chess_teacher.pipelines.baseline_dump.ingest import ensure_dump_account, raw_game_from_sample
from chess_teacher.pipelines.baseline_dump.tables import DumpRawGame
from chess_teacher.pipelines.neural_network.lichess_dump_sample import sample_lichess_dump
from chess_teacher.pipelines.neural_network.rating_bands import convert_lichess_rating
from chess_teacher.utils.db.client import DatabaseClient, MergeStrategy
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext, PipelineStep
from chess_teacher.utils.pipeline_utils.pipeline_steps import LoadingStrategy, LoadToDatabaseStep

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


class WriteDumpRawGamesStep(LoadToDatabaseStep):
    """Sample one speed and bucket, then load the dump raw-games table."""

    def __init__(self, *, speed: str, bucket: str, seed: int = 0) -> None:
        super().__init__(
            name="WriteDumpRawGames",
            data_class=DumpRawGame,
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=MergeStrategy.upsert(),
        )
        self.speed = speed
        self.bucket = bucket
        self.seed = seed

    def _load_records(self, db_client: DatabaseClient, context: PipelineContext) -> pl.DataFrame:
        dump_path = context.extras.get(DUMP_PATH_EXTRA)
        if not isinstance(dump_path, Path):
            raise ValueError("WriteDumpRawGames requires a downloaded dump path")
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
        if not sample.records:
            self.logger.info(
                "[%s] No sampled games speed=%s bucket=%s",
                self.name,
                self.speed,
                self.bucket,
            )
            return pl.DataFrame()
        account = ensure_dump_account(db_client, speed=self.speed, bucket=self.bucket)
        context.extras[DUMP_ACCOUNT_EXTRA] = account
        rows = [raw_game_from_sample(record, account)._to_db_record() for record in sample.records]
        self.logger.info(
            "[%s] Sampled games=%s account=%s",
            self.name,
            len(rows),
            account.account_id,
        )
        return pl.DataFrame(rows)
