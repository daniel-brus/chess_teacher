"""Rate one bot against a Stockfish UCI_Elo anchor.

A 100-game sample against an opponent the bot splits points with is about
±35 Elo. If the bot wins or loses the first six games with no draws, the
anchor steps by 400 Elo and those games are kept.
"""

from __future__ import annotations

import argparse
import time

from chess_teacher.bots.arena import UCI_ELO_MAX, UCI_ELO_MIN
from chess_teacher.bots.strength_steps import StrengthRequest, run_baseline_strength_pipeline
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult
from chess_teacher.utils.process_utils import log_script_runtime_context

logger = get_logger()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate bot playing strength.")
    parser.add_argument(
        "--subject",
        required=True,
        help=("random, stockfish:elo:N, baseline:vN, or personal:{user_id}:{version}."),
    )
    parser.add_argument(
        "--anchor",
        type=int,
        required=True,
        help=f"Stockfish UCI_Elo to start from ({UCI_ELO_MIN}-{UCI_ELO_MAX}).",
    )
    parser.add_argument("--games", type=int, default=100, help="Games once the score is mixed.")
    parser.add_argument(
        "--max-plies",
        type=int,
        default=200,
        help="Hard stop. Must stay above 100 so the 50-move rule can fire.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for a random subject.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    log_script_runtime_context(logger, script="baseline_strength")
    if not UCI_ELO_MIN <= args.anchor <= UCI_ELO_MAX:
        logger.warning("Anchor %s is outside %s..%s.", args.anchor, UCI_ELO_MIN, UCI_ELO_MAX)
        return 1
    if args.games < 1 or args.max_plies < 1:
        logger.warning("Games and max plies must be positive.")
        return 1

    request = StrengthRequest(
        subject_spec=args.subject,
        anchor_elo=args.anchor,
        n_games=args.games,
        max_plies=args.max_plies,
        seed=args.seed,
    )
    logger.info("Baseline strength job started subject=%s anchor=%s.", args.subject, args.anchor)
    started_at = time.monotonic()
    result = run_baseline_strength_pipeline(request)
    duration_s = time.monotonic() - started_at
    logger.info(
        "Baseline strength finished result=%s duration_s=%.1f run_id=%s",
        result.result.value,
        duration_s,
        result.run_id,
    )
    if result.result in {PipelineResult.FAILURE, PipelineResult.PARTIAL}:
        for error_message in result.error_messages:
            logger.warning("Strength pipeline error: %s", error_message)
        return 1
    return 0


if __name__ == "__main__":
    from chess_teacher.utils.process_utils import run_script_main

    run_script_main(main)
