"""Train one rating-band baseline from the dump tables.

Uses the existing training steps. It does not write the live baseline model
table, and it does not promote. Each round uses the dump batch and epoch
settings. The job repeats rounds until the dump queue is empty.
"""

from __future__ import annotations

import json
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

# Far above the live 10,000-move incremental batch. The job still repeats
# rounds, because one bucket can hold more moves than one fit should load.
DUMP_MAX_MOVES_PER_BATCH = 50_000
DUMP_MAX_MOVES_PER_VAL_EVAL = 20_000
DUMP_EPOCHS = 40
DUMP_BATCH_SIZE = 128


class DumpBaselineTraining:
    """One frozen baseline chain, scoped to one dump account."""

    split_version = DEFAULT_SPLIT_SALT
    min_new_moves = 1
    considers_parent_baseline = False
    epochs = DUMP_EPOCHS
    batch_size = DUMP_BATCH_SIZE

    def __init__(self, *, speed: str, bucket: str, account_id: str, artifact_dir: Path) -> None:
        self.speed = speed
        self.bucket = bucket
        self.account_id = account_id
        self.artifact_dir = artifact_dir
        self.pipeline_name = f"dump_baseline_{speed}_{bucket}"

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
        return self._store(db_client).fetch_unprocessed_train_batch(
            split_version=self.split_version,
            flag_column=PROCESSED_FLAG_BASELINE,
            extra_where=self._where(),
            limit=DUMP_MAX_MOVES_PER_BATCH,
        )

    def load_eval_datums(self, db_client: DatabaseClient) -> list[TrainingDatum]:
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

        return HybridBoardTrainer(epochs=self.epochs, batch_size=self.batch_size).fit(
            datums, weights_path=weights_path
        )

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
