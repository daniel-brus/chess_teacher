"""Unscheduled rating-band baseline job built from the existing pipelines."""

from __future__ import annotations

from pathlib import Path

from chess_teacher.pipelines.baseline_dump.pipeline import (
    DumpBucketResult,
    run_dump_bucket_pipeline,
)
from chess_teacher.pipelines.neural_network.rating_bands import BASELINE_SPEEDS, RATING_BUCKETS
from chess_teacher.utils.db.client import get_db_client


def run_dump_baseline_job(
    *,
    month: str,
    download_dir: Path,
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
                month=month,
                download_dir=download_dir,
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
