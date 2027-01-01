"""One-time rating-band baseline job on the existing pipelines.

Run::

    python scripts/ops/rating_band_baseline_job.py --month 2026-11 --output-dir storage/rating-baselines

Buckets run one after another. For each one the monthly dump is streamed and
sampled, then the games are preprocessed and trained on, and their data is
deleted. The compressed dump is not saved.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chess_teacher.bots.dump_baseline_score import score_dump_baseline
from chess_teacher.pipelines.baseline_dump.job import run_dump_baseline_job
from chess_teacher.pipelines.baseline_dump.lichess_dump_sample import (
    DEFAULT_RECORDS_PER_BUCKET_CAP,
)
from chess_teacher.pipelines.neural_network.model.tf_runtime import ensure_tensorflow_logging
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.process_utils import log_script_runtime_context, run_script_main

ensure_tensorflow_logging()
logger = get_logger()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--month", required=True, help="Stream and sample this YYYY-MM Lichess dump"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--speed", choices=("blitz", "rapid"), default=None)
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=10_000)
    parser.add_argument(
        "--max-games", type=int, default=DEFAULT_RECORDS_PER_BUCKET_CAP, help="Games per bucket"
    )
    parser.add_argument(
        "--plateau-patience",
        type=int,
        default=0,
        help="Stop a bucket after this many scored rounds without gain (0 = off)",
    )
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--skip-score", action="store_true")
    parser.add_argument("--arena-games", type=int, default=100)
    args = parser.parse_args()
    log_script_runtime_context(logger=logger, script="rating_band_baseline_job")
    logger.info(
        "rating_band_baseline_job month=%s speed=%s bucket=%s sample_only=%s skip_score=%s",
        args.month,
        args.speed,
        args.bucket,
        args.sample_only,
        args.skip_score,
    )
    results = run_dump_baseline_job(
        month=args.month,
        output_dir=args.output_dir,
        speed=args.speed,
        bucket=args.bucket,
        seed=args.seed,
        max_rounds=max(1, args.max_rounds),
        preprocess=not args.sample_only,
        train=not args.sample_only,
        records_cap=max(1, args.max_games),
        plateau_patience=max(0, args.plateau_patience),
    )
    if args.sample_only or args.skip_score:
        return 0
    for result in results:
        if result.model is None:
            continue
        score_dump_baseline(result.model, games=max(1, args.arena_games))
    return 0


if __name__ == "__main__":
    run_script_main(main)
