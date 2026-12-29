"""One-time rating-band baseline job on the existing pipelines.

Run::

    python scripts/ops/rating_band_baseline_job.py --month 2026-11 --output-dir storage/rating-baselines
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chess_teacher.pipelines.baseline_dump.job import ensure_dump_file, run_dump_baseline_job
from chess_teacher.pipelines.neural_network.tf_runtime import ensure_tensorflow_logging
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.process_utils import log_script_runtime_context, run_script_main

ensure_tensorflow_logging()
logger = get_logger()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=None, help="Local Lichess PGN or PGN.zst")
    parser.add_argument(
        "--month", default=None, help="Download this YYYY-MM dump if --dump is omitted"
    )
    parser.add_argument("--download-dir", type=Path, default=Path("storage/lichess-dumps"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--speed", choices=("blitz", "rapid"), default=None)
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=10_000)
    parser.add_argument("--sample-only", action="store_true")
    args = parser.parse_args()
    log_script_runtime_context(logger=logger, script="rating_band_baseline_job")
    dump_path = ensure_dump_file(args.dump, args.month, args.download_dir)
    run_dump_baseline_job(
        dump_path=dump_path,
        output_dir=args.output_dir,
        speed=args.speed,
        bucket=args.bucket,
        seed=args.seed,
        max_rounds=max(1, args.max_rounds),
        preprocess=not args.sample_only,
        train=not args.sample_only,
    )
    return 0


if __name__ == "__main__":
    run_script_main(main)
