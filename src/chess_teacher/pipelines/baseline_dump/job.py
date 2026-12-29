"""Unscheduled rating-band baseline job built from the existing pipelines."""

from __future__ import annotations

import re
from pathlib import Path

import requests

from chess_teacher.pipelines.baseline_dump.ingest import bucket_username, write_dump_sample
from chess_teacher.pipelines.baseline_dump.training import DumpBaselineTraining
from chess_teacher.pipelines.neural_network.lichess_dump_sample import sample_lichess_dump
from chess_teacher.pipelines.neural_network.main import run_training_scheme_pipeline
from chess_teacher.pipelines.neural_network.rating_bands import (
    BASELINE_SPEEDS,
    RATING_BUCKETS,
    convert_lichess_rating,
)
from chess_teacher.pipelines.preprocessing.main import run_preprocessing_pipeline
from chess_teacher.platform.account import Account, AccountPlatform
from chess_teacher.utils.db.client import get_db_client
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.table_set import using_dump_tables

logger = get_logger()

_LICHESS_DUMP_URL = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
)
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")


def ensure_dump_file(dump: Path | None, month: str | None, download_dir: Path) -> Path:
    if dump is not None:
        return dump
    if not month:
        raise ValueError("pass --dump or --month")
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


def train_until_dump_queue_empty(scheme: DumpBaselineTraining, *, max_rounds: int) -> int:
    """Repeat the existing training pipeline until this dump account has no pending moves."""
    rounds = 0
    db_client = get_db_client()
    while rounds < max_rounds:
        pending = scheme.count_pending(db_client)
        if pending < scheme.min_new_moves:
            break
        run_training_scheme_pipeline(scheme, promote=False)
        rounds += 1
        remaining = scheme.count_pending(db_client)
        if remaining >= pending:
            raise RuntimeError(
                f"dump training made no progress for {scheme.pipeline_name}: pending={remaining}"
            )
    return rounds


def run_dump_baseline_job(
    *,
    dump_path: Path,
    output_dir: Path,
    speed: str | None = None,
    bucket: str | None = None,
    seed: int = 0,
    max_rounds: int = 10_000,
    preprocess: bool = True,
    train: bool = True,
) -> None:
    chains = [
        (chain_speed.value, chain_bucket.value)
        for chain_speed in BASELINE_SPEEDS
        for chain_bucket in RATING_BUCKETS
    ]
    if speed is not None:
        chains = [chain for chain in chains if chain[0] == speed]
    if bucket is not None:
        chains = [chain for chain in chains if chain[1] == bucket]
    db_client = get_db_client()
    for chain_speed, chain_bucket in chains:
        sample = sample_lichess_dump(
            dump_path,
            speed=chain_speed,
            bucket=chain_bucket,
            convert_rating=lambda rating, game_speed: round(
                convert_lichess_rating(rating, game_speed)
            ),
            seed=seed,
        )
        if not sample.records:
            logger.info("Dump sample speed=%s bucket=%s games=0", chain_speed, chain_bucket)
            continue
        account = write_dump_sample(
            db_client,
            sample.records,
            speed=chain_speed,
            bucket=chain_bucket,
        )
        logger.info(
            "Dump sample speed=%s bucket=%s games=%s account=%s",
            chain_speed,
            chain_bucket,
            len(sample.records),
            account.account_id,
        )
        if not preprocess and not train:
            continue
        with using_dump_tables():
            account = Account.from_username_and_platform(
                bucket_username(chain_speed, chain_bucket),
                AccountPlatform.LICHESS,
            )
            if preprocess:
                run_preprocessing_pipeline(
                    f"dump:{chain_speed}:{chain_bucket}",
                    account,
                )
            if train:
                scheme = DumpBaselineTraining(
                    speed=chain_speed,
                    bucket=chain_bucket,
                    account_id=account.account_id,
                    artifact_dir=output_dir / chain_speed / chain_bucket,
                )
                rounds = train_until_dump_queue_empty(scheme, max_rounds=max_rounds)
                logger.info(
                    "Dump training speed=%s bucket=%s rounds=%s",
                    chain_speed,
                    chain_bucket,
                    rounds,
                )
