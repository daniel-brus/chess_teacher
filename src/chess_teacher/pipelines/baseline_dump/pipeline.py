"""One rating-band baseline pipeline: dump tables, dump training settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from chess_teacher.pipelines.baseline_dump.ingest import write_dump_sample
from chess_teacher.pipelines.baseline_dump.tables import (
    DumpAccount,
    DumpBucketBaseline,
    DumpGame,
    DumpGameSplitAssignment,
    DumpMove,
    DumpMoveCharacteristics,
    DumpRawGame,
)
from chess_teacher.pipelines.baseline_dump.training import DumpBaselineTraining
from chess_teacher.pipelines.neural_network.lichess_dump_sample import sample_lichess_dump
from chess_teacher.pipelines.neural_network.main import run_training_scheme_pipeline
from chess_teacher.pipelines.neural_network.rating_bands import convert_lichess_rating
from chess_teacher.pipelines.preprocessing.main import run_preprocessing_pipeline
from chess_teacher.utils.db.client import DatabaseClient, get_db_client
from chess_teacher.utils.logging import get_logger

logger = get_logger()

# A dump fit can run longer than the live incremental window.
_DUMP_TRAIN_LOCK_HOURS = 24.0


@dataclass(frozen=True)
class DumpBucketResult:
    speed: str
    bucket: str
    account_id: str
    games: int
    rounds: int
    model: DumpBucketBaseline | None


def run_dump_bucket_pipeline(
    db_client: DatabaseClient,
    dump_path: Path,
    *,
    speed: str,
    bucket: str,
    output_dir: Path,
    seed: int = 0,
    max_rounds: int = 10_000,
    preprocess: bool = True,
    train: bool = True,
) -> DumpBucketResult:
    """Sample one bucket, preprocess it, and train until the dump queue is empty."""
    sample = sample_lichess_dump(
        dump_path,
        speed=speed,
        bucket=bucket,
        convert_rating=lambda rating, game_speed: round(convert_lichess_rating(rating, game_speed)),
        seed=seed,
    )
    if not sample.records:
        logger.info("Dump sample speed=%s bucket=%s games=0", speed, bucket)
        return DumpBucketResult(
            speed=speed,
            bucket=bucket,
            account_id="",
            games=0,
            rounds=0,
            model=None,
        )
    account = write_dump_sample(
        db_client,
        sample.records,
        speed=speed,
        bucket=bucket,
    )
    logger.info(
        "Dump sample speed=%s bucket=%s games=%s account=%s",
        speed,
        bucket,
        len(sample.records),
        account.account_id,
    )
    if preprocess:
        run_preprocessing_pipeline(
            f"dump:{speed}:{bucket}",
            account,
            raw_games_class=DumpRawGame,
            games_class=DumpGame,
            moves_class=DumpMove,
            characteristics_class=DumpMoveCharacteristics,
            splits_class=DumpGameSplitAssignment,
            accounts_class=DumpAccount,
        )
    rounds = 0
    model = None
    if train:
        scheme = DumpBaselineTraining(
            speed=speed,
            bucket=bucket,
            account_id=account.account_id,
            artifact_dir=output_dir / speed / bucket,
        )
        rounds = _train_until_empty(scheme, max_rounds=max_rounds)
        model = DumpBucketBaseline.fetch_latest(db_client, speed=speed, bucket=bucket)
        logger.info(
            "Dump training speed=%s bucket=%s rounds=%s version=%s",
            speed,
            bucket,
            rounds,
            None if model is None else model.version,
        )
    return DumpBucketResult(
        speed=speed,
        bucket=bucket,
        account_id=account.account_id,
        games=len(sample.records),
        rounds=rounds,
        model=model,
    )


def _train_until_empty(scheme: DumpBaselineTraining, *, max_rounds: int) -> int:
    rounds = 0
    db_client = get_db_client()
    while rounds < max_rounds:
        pending = scheme.count_pending(db_client)
        if pending < scheme.min_new_moves:
            break
        run_training_scheme_pipeline(
            scheme,
            promote=False,
            account_id=scheme.account_id,
            lock_timeout_hours=_DUMP_TRAIN_LOCK_HOURS,
        )
        rounds += 1
        remaining = scheme.count_pending(db_client)
        if remaining >= pending:
            raise RuntimeError(
                f"dump training made no progress for {scheme.pipeline_name}: pending={remaining}"
            )
    return rounds
