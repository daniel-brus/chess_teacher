"""Rating-band baseline pipelines: stream-sample the dump, then preprocess and train."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from chess_teacher.pipelines.baseline_dump.ingest import bucket_username, ensure_dump_account
from chess_teacher.pipelines.baseline_dump.pipeline_steps import (
    DUMP_SAMPLES_EXTRA,
    StreamSampleDumpStep,
    dump_chain_key,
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


def build_dump_sample_pipeline(
    *,
    month: str,
    chains: Sequence[tuple[str, str]],
    seed: int = 0,
) -> Pipeline:
    """Stream the monthly dump once and write sampled JSONL for each chain."""
    return Pipeline(
        name=f"dump_sample_{month}",
        user_id=f"dump:{month}",
        steps=[StreamSampleDumpStep(month=month, chains=chains, seed=seed)],
        lock_timeout_hours=_DUMP_LOCK_HOURS,
    )


def build_dump_load_pipeline(*, speed: str, bucket: str) -> Pipeline:
    """Load one bucket's sampled JSONL into the dump raw-game table."""
    account = DumpAccount.from_username_and_platform(
        bucket_username(speed, bucket),
        AccountPlatform.LICHESS,
    )
    return Pipeline(
        name=f"dump_load_{speed}_{bucket}",
        user_id=f"dump:{speed}:{bucket}",
        account_id=account.account_id,
        steps=[
            LoadIngestedFilesToDB(
                accounts_class=DumpAccount,
                raw_games_class=DumpRawGame,
            ),
        ],
        lock_timeout_hours=_DUMP_LOCK_HOURS,
    )


def run_dump_sample_pipeline(
    *,
    month: str,
    chains: Sequence[tuple[str, str]],
    seed: int = 0,
) -> tuple[PipelineRunResult, PipelineContext]:
    """Stream-sample every requested chain and stage the JSONL files."""
    pipeline = build_dump_sample_pipeline(month=month, chains=chains, seed=seed)
    return pipeline.run(), pipeline.context


def sample_chain_games(context: PipelineContext, *, speed: str, bucket: str) -> int:
    raw = context.extras.get(DUMP_SAMPLES_EXTRA)
    if not isinstance(raw, dict):
        raise ValueError("dump sample results are missing")
    item = raw.get(dump_chain_key(speed, bucket))
    if not isinstance(item, dict):
        raise ValueError(f"dump sample missing for {speed} {bucket}")
    return int(item.get("games") or 0)


def run_dump_bucket_pipeline(
    db_client: DatabaseClient,
    *,
    speed: str,
    bucket: str,
    games: int,
    output_dir: Path,
    max_rounds: int = 10_000,
    preprocess: bool = True,
    train: bool = True,
) -> DumpBucketResult:
    """Load one already sampled bucket, preprocess it, and train until the queue is empty."""
    if games == 0:
        logger.info("Dump sample speed=%s bucket=%s games=0", speed, bucket)
        return DumpBucketResult(
            speed=speed,
            bucket=bucket,
            account_id="",
            games=0,
            rounds=0,
            model=None,
        )
    logger.info(
        "Dump bucket start speed=%s bucket=%s games=%s preprocess=%s train=%s",
        speed,
        bucket,
        games,
        preprocess,
        train,
    )
    account = ensure_dump_account(db_client, speed=speed, bucket=bucket)
    loaded = build_dump_load_pipeline(speed=speed, bucket=bucket).run()
    if loaded.result != PipelineResult.SUCCESS:
        raise RuntimeError(
            f"dump load failed for {speed} {bucket}: {', '.join(loaded.error_messages)}"
        )
    if preprocess:
        logger.info(
            "Dump preprocess start speed=%s bucket=%s account=%s",
            speed,
            bucket,
            account.account_id,
        )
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
            logger.info(
                "Dump training queue empty pipeline=%s rounds=%s",
                scheme.pipeline_name,
                rounds,
            )
            break
        logger.info(
            "Dump training round start pipeline=%s round=%s pending=%s",
            scheme.pipeline_name,
            rounds + 1,
            pending,
        )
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
