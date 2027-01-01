"""Train one rating-band baseline from the dump tables.

Uses the existing training steps. It does not write the live baseline model
table, and it does not promote. Each round uses the dump batch size and a
scheduled epoch count and learning rate. The job repeats rounds until the dump queue is empty.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chess_teacher.pipelines.baseline_dump.tables import (
    DumpBucketBaseline,
    DumpGame,
    DumpGameSplitAssignment,
    DumpMove,
    DumpMoveCharacteristics,
)
from chess_teacher.pipelines.neural_network.data.create_training_set import (
    TrainingDataStore,
    TrainingDatum,
    account_id_in_sql,
)
from chess_teacher.pipelines.neural_network.data.models import PROCESSED_FLAG_BASELINE
from chess_teacher.pipelines.neural_network.data.split_registry import SplitRegistry
from chess_teacher.pipelines.neural_network.data.splits import DEFAULT_SPLIT_SALT
from chess_teacher.pipelines.neural_network.training.eval_metrics import EvalMetrics
from chess_teacher.pipelines.neural_network.training.offline_eval import load_registry_val_datums
from chess_teacher.pipelines.neural_network.training.training_scheme import (
    ModelHandle,
    ParentBaselineDecision,
    PromotionDecision,
)
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.general_utils import get_current_datetime
from chess_teacher.utils.logging import get_logger

logger = get_logger()

# Above the live 10,000-move incremental batch, but small enough to bound
# memory and training-slot hold time. The job repeats rounds until empty.
DUMP_MAX_MOVES_PER_BATCH = 20_000
DUMP_MAX_MOVES_PER_VAL_EVAL = 20_000
DUMP_BATCH_SIZE = 128
DUMP_EVAL_EVERY = 3
# Smallest top-1 gain that counts as progress for early stopping.
DUMP_PLATEAU_MIN_DELTA = 0.002


@dataclass(frozen=True)
class DumpRoundPlan:
    epochs: int
    learning_rate: float
    evaluate: bool


def plan_dump_round(
    round_index: int,
    total_rounds: int,
    *,
    cold_start: bool,
    last: bool = False,
) -> DumpRoundPlan:
    """Epochs and learning rate for one round. Phases scale with the bucket size."""
    early = min(4, max(1, total_rounds // 4))
    settle = min(15, total_rounds // 5)
    final = last or round_index >= total_rounds - 1
    evaluate = round_index == 0 or final or (round_index + 1) % DUMP_EVAL_EVERY == 0
    if round_index == 0 and cold_start:
        return DumpRoundPlan(10, 1e-3, evaluate)
    if last or round_index >= total_rounds - settle:
        return DumpRoundPlan(1, 1e-4, evaluate)
    if cold_start and round_index <= early:
        return DumpRoundPlan(4, 1e-3, evaluate)
    return DumpRoundPlan(2, 3e-4, evaluate)


class DumpBaselineTraining:
    """One frozen baseline chain, scoped to one dump account."""

    split_version = DEFAULT_SPLIT_SALT
    min_new_moves = 1
    # Back-to-back rounds must let waiting user and nightly training go first.
    low_priority = True
    considers_parent_baseline = False
    epochs = 10
    learning_rate = 1e-3
    batch_size = DUMP_BATCH_SIZE
    # Every scored round uses the same validation games, so the curve is comparable.
    score_parent = False

    def __init__(
        self,
        *,
        speed: str,
        bucket: str,
        account_id: str,
        artifact_dir: Path,
        plateau_patience: int = 0,
    ) -> None:
        self.speed = speed
        self.bucket = bucket
        self.account_id = account_id
        self.artifact_dir = artifact_dir
        self.pipeline_name = f"dump_baseline_{speed}_{bucket}"
        self.plateau_patience = plateau_patience
        self._total_rounds = 0
        self._cold_start = True
        self._evaluate = True
        self._best_top1: float | None = None
        self._stale_evals = 0
        self._settling = False

    def plan_round(self, db_client: DatabaseClient, *, round_index: int, pending: int) -> None:
        """Set this round's fit settings before the training steps are built."""
        if round_index == 0:
            self._total_rounds = math.ceil(pending / DUMP_MAX_MOVES_PER_BATCH)
            self._cold_start = self.resolve_parent(db_client) is None
        self._settling = self._plateaued()
        plan = plan_dump_round(
            round_index, self._total_rounds, cold_start=self._cold_start, last=self._settling
        )
        self.epochs = plan.epochs
        self.learning_rate = plan.learning_rate
        self._evaluate = plan.evaluate or pending <= DUMP_MAX_MOVES_PER_BATCH
        logger.info(
            "Dump round plan pipeline=%s round=%s/%s epochs=%s lr=%s evaluate=%s",
            self.pipeline_name,
            round_index + 1,
            self._total_rounds,
            self.epochs,
            self.learning_rate,
            self._evaluate,
        )

    def finished_early(self) -> bool:
        """True once the settling round after a plateau has run."""
        return self._settling

    def _plateaued(self) -> bool:
        return self.plateau_patience > 0 and self._stale_evals >= self.plateau_patience

    def _note_score(self, metrics: dict[str, Any]) -> None:
        top1 = metrics.get("val_top1_overall")
        if not isinstance(top1, (int, float)):
            return
        if self._best_top1 is None or top1 >= self._best_top1 + DUMP_PLATEAU_MIN_DELTA:
            self._best_top1 = float(top1)
            self._stale_evals = 0
        else:
            self._stale_evals += 1

    def _store(self, db_client: DatabaseClient) -> TrainingDataStore:
        return TrainingDataStore(
            db_client,
            games_class=DumpGame,
            moves_class=DumpMove,
            characteristics_class=DumpMoveCharacteristics,
            splits_class=DumpGameSplitAssignment,
        )

    def _registry(self, db_client: DatabaseClient) -> SplitRegistry:
        return SplitRegistry(
            db_client,
            split_version=self.split_version,
            games_class=DumpGame,
            moves_class=DumpMove,
            characteristics_class=DumpMoveCharacteristics,
            splits_class=DumpGameSplitAssignment,
        )

    def _where(self) -> str:
        return account_id_in_sql([self.account_id])

    def note_checked(self, db_client: DatabaseClient) -> None:
        del db_client

    def align_personal_queue(self, db_client: DatabaseClient) -> None:
        del db_client

    def count_pending(self, db_client: DatabaseClient) -> int:
        return self._store(db_client).count_unprocessed_train(
            split_version=self.split_version,
            flag_column=PROCESSED_FLAG_BASELINE,
            extra_where=self._where(),
        )

    def resolve_parent(self, db_client: DatabaseClient) -> ModelHandle | None:
        latest = DumpBucketBaseline.fetch_latest(db_client, speed=self.speed, bucket=self.bucket)
        if latest is None or not latest.model_uri:
            return None
        return ModelHandle(
            key=latest.version,
            weights_uri=latest.model_uri,
            compatible=True,
            kind="dump_baseline",
        )

    def load_train_batch(self, db_client: DatabaseClient) -> tuple[list[TrainingDatum], list[str]]:
        datums, game_ids = self._store(db_client).fetch_unprocessed_train_batch(
            split_version=self.split_version,
            flag_column=PROCESSED_FLAG_BASELINE,
            extra_where=self._where(),
            limit=DUMP_MAX_MOVES_PER_BATCH,
        )
        # The queue is grouped by game and the trainer keeps that order.
        datums = list(datums)
        random.Random(game_ids[0] if game_ids else 0).shuffle(datums)
        return datums, game_ids

    def load_eval_datums(self, db_client: DatabaseClient) -> list[TrainingDatum]:
        if not self._evaluate:
            return []
        return load_registry_val_datums(
            db_client,
            split_version=self.split_version,
            limit=DUMP_MAX_MOVES_PER_VAL_EVAL,
            extra_where=self._where(),
            games_class=DumpGame,
            moves_class=DumpMove,
            characteristics_class=DumpMoveCharacteristics,
            splits_class=DumpGameSplitAssignment,
        )

    def fit(
        self,
        datums: list[TrainingDatum],
        *,
        weights_path: Path | None,
    ) -> tuple[Any, dict[str, float]]:
        from chess_teacher.pipelines.neural_network.model.board_encoder import HybridBoardTrainer

        return HybridBoardTrainer(
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            warm_learning_rate=self.learning_rate,
        ).fit(datums, weights_path=weights_path)

    def save(self, model: Any, path: Path) -> None:
        from chess_teacher.pipelines.neural_network.model.board_encoder import HybridBoardTrainer

        HybridBoardTrainer.save(model, path)

    def next_version(self, db_client: DatabaseClient) -> str:
        latest = DumpBucketBaseline.fetch_latest(db_client, speed=self.speed, bucket=self.bucket)
        if latest is None:
            return "v1"
        current = latest.version
        if current.startswith("v") and current[1:].isdigit():
            return f"v{int(current[1:]) + 1}"
        return "v1"

    def insert_candidate(
        self,
        db_client: DatabaseClient,
        *,
        version: str,
        model_uri: str,
        mlflow_run_id: str | None,
        metrics_json: str,
        parent: ModelHandle | None,
    ) -> ModelHandle:
        del parent
        trained_at = get_current_datetime()
        row = DumpBucketBaseline(
            id=DumpBucketBaseline.generate_id({
                "speed": self.speed,
                "bucket": self.bucket,
                "version": version,
            }),
            speed=self.speed,
            bucket=self.bucket,
            version=version,
            model_uri=model_uri,
            trained_at=trained_at,
            mlflow_run_id=mlflow_run_id,
            eligible=False,
        )
        row.save_to_db(db_client)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "speed": self.speed,
            "bucket": self.bucket,
            "version": version,
            "model_uri": model_uri,
            "mlflow_run_id": mlflow_run_id,
            "metrics": json.loads(metrics_json) if metrics_json else {},
        }
        self._note_score(payload["metrics"])
        logger.info(
            "Dump round result pipeline=%s version=%s metrics=%s",
            self.pipeline_name,
            version,
            metrics_json,
        )
        (self.artifact_dir / f"{version}.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.artifact_dir / "latest.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        return ModelHandle(
            key=version,
            weights_uri=model_uri,
            compatible=True,
            kind="dump_baseline",
            payload=row,
        )

    def mark_trained(self, db_client: DatabaseClient, game_ids: list[str]) -> None:
        self._registry(db_client).mark_processed(
            game_ids,
            flag_column=PROCESSED_FLAG_BASELINE,
        )

    def note_rejected(self, db_client: DatabaseClient, game_ids: list[str]) -> None:
        self._registry(db_client).note_attempt(
            game_ids,
            flag_column=PROCESSED_FLAG_BASELINE,
        )

    def decide_promotion(
        self,
        *,
        candidate_eval: EvalMetrics | None,
        parent: ModelHandle | None,
        parent_eval: EvalMetrics | None,
    ) -> PromotionDecision:
        del candidate_eval, parent, parent_eval
        return PromotionDecision(False, "dump baselines are not promoted by this job")

    def apply_promotion(self, db_client: DatabaseClient, **kwargs: Any) -> ModelHandle:
        del db_client, kwargs
        raise RuntimeError("dump baseline training does not promote")

    def current_parent_baseline(self, db_client: DatabaseClient) -> ModelHandle | None:
        del db_client
        return None

    def decide_parent_baseline(self, **kwargs: Any) -> ParentBaselineDecision:
        del kwargs
        return ParentBaselineDecision(False, "dump baselines do not move the live parent")

    def apply_parent_baseline(self, db_client: DatabaseClient, **kwargs: Any) -> ModelHandle:
        del db_client, kwargs
        raise RuntimeError("dump baseline training does not adopt a live parent")
