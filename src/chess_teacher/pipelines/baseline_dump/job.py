"""Unscheduled rating-band baseline job built from the existing pipelines."""

from __future__ import annotations

import re
from pathlib import Path

import requests

from chess_teacher.pipelines.baseline_dump.pipeline import (
    DumpBucketResult,
    run_dump_bucket_pipeline,
)
from chess_teacher.pipelines.neural_network.rating_bands import BASELINE_SPEEDS, RATING_BUCKETS
from chess_teacher.utils.db.client import get_db_client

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
) -> list[DumpBucketResult]:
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
    results: list[DumpBucketResult] = []
    for chain_speed, chain_bucket in chains:
        results.append(
            run_dump_bucket_pipeline(
                db_client,
                dump_path,
                speed=chain_speed,
                bucket=chain_bucket,
                output_dir=output_dir,
                seed=seed,
                max_rounds=max_rounds,
                preprocess=preprocess,
                train=train,
            )
        )
    return results
