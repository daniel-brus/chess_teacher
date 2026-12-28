"""One-time rating-band baseline job. Does not change live training.

Run::

    python scripts/ops/rating_band_baseline_job.py --dump path/to/lichess.pgn --output-dir storage/rating-baselines
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chess_teacher.pipelines.neural_network.rating_band_job import run_rating_band_job
from chess_teacher.pipelines.neural_network.tf_runtime import ensure_tensorflow_logging
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.process_utils import log_script_runtime_context, run_script_main

ensure_tensorflow_logging()
logger = get_logger()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", required=True, type=Path, help="Local Lichess PGN or PGN.zst")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--speed", choices=("blitz", "rapid"), default=None)
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-moves", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-suite", action="store_true")
    args = parser.parse_args()
    log_script_runtime_context(logger=logger, script="rating_band_baseline_job")
    run_rating_band_job(
        dump_path=args.dump,
        output_dir=args.output_dir,
        speed=args.speed,
        bucket=args.bucket,
        seed=args.seed,
        max_moves=args.max_moves,
        train=not args.skip_train,
        run_suite=not args.skip_suite,
    )
    return 0


if __name__ == "__main__":
    run_script_main(main)
