"""Unscheduled rating-band baseline job built from the existing pipelines."""

from __future__ import annotations

from pathlib import Path

from chess_teacher.pipelines.baseline_dump.pipeline import (
    DumpBucketResult,
    run_dump_bucket_pipeline,
    run_dump_sample_pipeline,
    sample_chain_games,
)
from chess_teacher.utils.chess_utils.rating_bands import BASELINE_SPEEDS, RATING_BUCKETS
from chess_teacher.utils.db.client import get_db_client
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult

logger = get_logger()


def run_dump_baseline_job(
    *,
    month: str,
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
    if not chains:
        raise ValueError("no dump chains matched the requested speed and bucket")
    logger.info(
        "Dump job start month=%s chains=%s seed=%s preprocess=%s train=%s output_dir=%s",
        month,
        ",".join(f"{chain_speed}:{chain_bucket}" for chain_speed, chain_bucket in chains),
        seed,
        preprocess,
        train,
        output_dir,
    )
    sampled, context = run_dump_sample_pipeline(month=month, chains=chains, seed=seed)
    if sampled.result != PipelineResult.SUCCESS:
        raise RuntimeError(f"dump sampling failed for {month}: {', '.join(sampled.error_messages)}")
    db_client = get_db_client()
    results: list[DumpBucketResult] = []
    for chain_speed, chain_bucket in chains:
        results.append(
            run_dump_bucket_pipeline(
                db_client,
                speed=chain_speed,
                bucket=chain_bucket,
                games=sample_chain_games(context, speed=chain_speed, bucket=chain_bucket),
                output_dir=output_dir,
                max_rounds=max_rounds,
                preprocess=preprocess,
                train=train,
            )
        )
    logger.info("Dump job done month=%s buckets=%s", month, len(results))
    return results
