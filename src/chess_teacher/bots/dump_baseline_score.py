"""Score one trained dump baseline with the position suite and the Elo arena."""

from __future__ import annotations

from dataclasses import replace

from chess_teacher.bots.arena import UCI_ELO_MAX, UCI_ELO_MIN
from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot
from chess_teacher.bots.position_suite import evaluate_suite
from chess_teacher.bots.strength_steps import StrengthRequest, run_baseline_strength_pipeline
from chess_teacher.pipelines.baseline_dump.tables import DumpBucketBaseline
from chess_teacher.pipelines.neural_network.data.models import StrengthRating
from chess_teacher.utils.chess_utils.rating_bands import bucket_arena_rating
from chess_teacher.utils.db.client import DatabaseClient, get_db_client
from chess_teacher.utils.general_utils import generate_ident_is_literal
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult

logger = get_logger()

DUMP_SUBJECT_PREFIX = "dump:"


def dump_subject_spec(speed: str, bucket: str) -> str:
    return f"{DUMP_SUBJECT_PREFIX}{speed}:{bucket}"


def parse_dump_subject(spec: str) -> tuple[str, str]:
    if not spec.startswith(DUMP_SUBJECT_PREFIX):
        raise ValueError(f"Unsupported dump subject {spec!r}.")
    rest = spec.removeprefix(DUMP_SUBJECT_PREFIX)
    speed, separator, bucket = rest.partition(":")
    if not separator or not speed or not bucket:
        raise ValueError(f"Unsupported dump subject {spec!r}. Use dump:{{speed}}:{{bucket}}.")
    return speed, bucket


def arena_anchor_for_bucket(bucket: str) -> int:
    """Start the arena at the bucket rating, clamped to Stockfish UCI_Elo."""
    rating = bucket_arena_rating(bucket)
    return min(UCI_ELO_MAX, max(UCI_ELO_MIN, rating))


def score_dump_baseline(
    model: DumpBucketBaseline,
    *,
    db_client: DatabaseClient | None = None,
    games: int = 100,
) -> DumpBucketBaseline:
    """Run the position suite, then the Elo arena, and store both scores."""
    db = db_client or get_db_client()
    bot = NeuralBaselineBot(
        model_uri=model.model_uri,
        version=model.version,
        display_name=f"Dump {model.speed} {model.bucket} {model.version}",
    )
    logger.info(
        "Dump score start speed=%s bucket=%s version=%s arena_games=%s",
        model.speed,
        model.bucket,
        model.version,
        games,
    )
    try:
        suite = evaluate_suite(lambda board: bot.choose_move(board), model.bucket)
    finally:
        bot.close()
    logger.info(
        "Dump suite speed=%s bucket=%s version=%s passed=%s blunder_rate=%.3f best_move_rate=%.3f",
        model.speed,
        model.bucket,
        model.version,
        suite.passed,
        suite.blunder_rate,
        suite.best_move_rate,
    )
    anchor = arena_anchor_for_bucket(model.bucket)
    subject = dump_subject_spec(model.speed, model.bucket)
    strength = run_baseline_strength_pipeline(
        StrengthRequest(
            subject_spec=subject,
            anchor_elo=anchor,
            n_games=games,
        )
    )
    if strength.result != PipelineResult.SUCCESS:
        raise RuntimeError(
            f"Arena scoring failed for {subject}: {', '.join(strength.error_messages)}"
        )
    elo, stderr = _latest_arena_scores(db, subject)
    scored = replace(
        model,
        suite_passed=suite.passed,
        suite_blunder_rate=suite.blunder_rate,
        suite_best_move_rate=suite.best_move_rate,
        eligible=suite.passed,
        arena_elo=elo,
        arena_stderr=stderr,
        arena_anchor_elo=anchor,
    )
    scored.save_to_db(db)
    logger.info(
        "Dump arena speed=%s bucket=%s version=%s elo=%s stderr=%s anchor=%s",
        model.speed,
        model.bucket,
        model.version,
        elo,
        stderr,
        anchor,
    )
    return scored


def _latest_arena_scores(
    db_client: DatabaseClient,
    subject_spec: str,
) -> tuple[float | None, float | None]:
    rows = StrengthRating.fetch_all_from_db(
        db_client,
        where=generate_ident_is_literal("bot_id", subject_spec),
        order_by='"computed_at" DESC',
        limit=1,
    )
    if not rows:
        return None, None
    return float(rows[0].elo), float(rows[0].stderr)
