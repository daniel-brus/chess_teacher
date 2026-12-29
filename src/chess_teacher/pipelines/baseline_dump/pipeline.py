"""Rating-band baseline pipelines: ingest the dump, then preprocess and train."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from chess_teacher.pipelines.baseline_dump.ingest import bucket_username
from chess_teacher.pipelines.baseline_dump.pipeline_steps import (
    DUMP_ACCOUNT_EXTRA,
    DUMP_GAME_COUNT_EXTRA,
    DownloadLichessDumpStep,
    WriteDumpIngestFilesStep,
)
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
from chess_teacher.pipelines.ingestion.pipeline_steps import LoadIngestedFilesToDB
from chess_teacher.pipelines.neural_network.training.main import run_training_scheme_pipeline
from chess_teacher.pipelines.preprocessing.main import run_preprocessing_pipeline
from chess_teacher.platform.account import AccountPlatform
from chess_teacher.utils.db.client import DatabaseClient, get_db_client
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_base import Pipeline, PipelineContext
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult, PipelineRunResult

logger = get_logger()

# Sampling a monthly dump, and a dump fit, can both run longer than the default lock.
_DUMP_LOCK_HOURS = 24.0


@dataclass(frozen=True)
class DumpBucketResult:
    speed: str
    bucket: str
    account_id: str
    games: int
    rounds: int
    model: DumpBucketBaseline | None


def build_dump_ingestion_pipeline(
    *,
    month: str,
    download_dir: Path,
    speed: str,
    bucket: str,
    seed: int = 0,
) -> Pipeline:
    """Download the monthly dump, then write this bucket's raw games."""
    account = DumpAccount.from_username_and_platform(
        bucket_username(speed, bucket),
        AccountPlatform.LICHESS,
    )
    return Pipeline(
        name=f"dump_ingestion_{speed}_{bucket}",
        user_id=f"dump:{speed}:{bucket}",
        account_id=account.account_id,
        steps=[
            DownloadLichessDumpStep(month=month, download_dir=download_dir),
            WriteDumpIngestFilesStep(speed=speed, bucket=bucket, seed=seed),
            LoadIngestedFilesToDB(
                accounts_class=DumpAccount,
                raw_games_class=DumpRawGame,
            ),
        ],
        lock_timeout_hours=_DUMP_LOCK_HOURS,
    )


def run_dump_ingestion_pipeline(
    *,
    month: str,
    download_dir: Path,
    speed: str,
    bucket: str,
    seed: int = 0,
) -> tuple[PipelineRunResult, PipelineContext]:
    """Download the monthly dump and write this bucket's raw games."""
    pipeline = build_dump_ingestion_pipeline(
        month=month,
        download_dir=download_dir,
        speed=speed,
        bucket=bucket,
        seed=seed,
    )
    return pipeline.run(), pipeline.context


def run_dump_bucket_pipeline(
    db_client: DatabaseClient,
    *,
    month: str,
    download_dir: Path,
    speed: str,
    bucket: str,
    output_dir: Path,
    seed: int = 0,
    max_rounds: int = 10_000,
    preprocess: bool = True,
    train: bool = True,
) -> DumpBucketResult:
    """Ingest one bucket, preprocess it, and train until the dump queue is empty."""
    ingested, context = run_dump_ingestion_pipeline(
        month=month,
        download_dir=download_dir,
        speed=speed,
        bucket=bucket,
        seed=seed,
    )
    if ingested.result != PipelineResult.SUCCESS:
        raise RuntimeError(
            f"dump ingestion failed for {speed} {bucket}: {', '.join(ingested.error_messages)}"
        )
    games = int(context.extras.get(DUMP_GAME_COUNT_EXTRA) or 0)
    account = context.extras.get(DUMP_ACCOUNT_EXTRA)
    if games == 0 or not isinstance(account, DumpAccount):
        logger.info("Dump sample speed=%s bucket=%s games=0", speed, bucket)
        return DumpBucketResult(
            speed=speed,
            bucket=bucket,
            account_id="",
            games=0,
            rounds=0,
            model=None,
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
        games=games,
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
            lock_timeout_hours=_DUMP_LOCK_HOURS,
        )
        rounds += 1
        remaining = scheme.count_pending(db_client)
        if remaining >= pending:
            raise RuntimeError(
                f"dump training made no progress for {scheme.pipeline_name}: pending={remaining}"
            )
    return rounds
