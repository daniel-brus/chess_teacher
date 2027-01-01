"""Scheduled dump training rounds on the shared training steps."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from chess_teacher.pipelines.baseline_dump import training
from chess_teacher.pipelines.baseline_dump.tables import DumpBucketBaseline
from chess_teacher.pipelines.baseline_dump.training import (
    DUMP_MAX_MOVES_PER_BATCH,
    DumpBaselineTraining,
    plan_dump_round,
)
from chess_teacher.pipelines.neural_network.training import scheme_steps
from chess_teacher.pipelines.neural_network.training.eval_metrics import EvalMetrics
from chess_teacher.pipelines.neural_network.training.mlflow_utils import MLflowTracker
from chess_teacher.pipelines.neural_network.training.training_scheme import ModelHandle
from chess_teacher.pipelines.neural_network.training.training_scores import TrainingScore
from chess_teacher.pipelines.neural_network.worker import remote_training, tf_worker
from chess_teacher.utils.pipeline_utils.pipeline_base import PIPELINE_RUN_ID_EXTRA, PipelineContext


def _scheme(tmp_path: Path, patience: int = 0) -> DumpBaselineTraining:
    return DumpBaselineTraining(
        speed="blitz",
        bucket="1300_1600",
        account_id="acct",
        artifact_dir=tmp_path,
        plateau_patience=patience,
    )


def _metrics(top1: float) -> EvalMetrics:
    return EvalMetrics(
        top1_overall=top1,
        top3_overall=top1,
        top1_sf_agree=top1,
        top3_sf_agree=top1,
        top1_sf_disagree=top1,
        top3_sf_disagree=top1,
        top1_overall_weighted=top1,
        n_eval=8,
        n_dropped=0,
        n_sf_agree=4,
        n_sf_disagree=4,
        sf_disagree_frac=0.5,
        sf_delta_mean_pawns=0.0,
    )


@pytest.fixture(autouse=True)
def _local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scheme_steps, "engine_worker_enabled", lambda: False)
    monkeypatch.setattr(DumpBucketBaseline, "fetch_latest", lambda *_a, **_k: None)


def _plan(index: int, total: int, cold: bool = True) -> tuple[int, float]:
    plan = plan_dump_round(index, total, cold_start=cold)
    return plan.epochs, plan.learning_rate


def test_schedule_scales_with_bucket_size() -> None:
    assert [_plan(i, 75) for i in (0, 4, 5, 59, 60, 74)] == [
        (10, 1e-3),
        (4, 1e-3),
        (2, 3e-4),
        (2, 3e-4),
        (1, 1e-4),
        (1, 1e-4),
    ]
    assert [_plan(i, 15)[0] for i in (0, 3, 4, 11, 12)] == [10, 4, 2, 2, 1]
    assert _plan(0, 15, cold=False) == (2, 3e-4)
    scored = [i for i in range(8) if plan_dump_round(i, 8, cold_start=True).evaluate]
    assert scored == [0, 2, 5, 7]


def test_unscored_round_loads_no_validation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(training, "load_registry_val_datums", lambda *_a, **_k: ["val"])
    scheme = _scheme(tmp_path)
    scheme.plan_round(MagicMock(), round_index=0, pending=10 * DUMP_MAX_MOVES_PER_BATCH)
    assert scheme.load_eval_datums(MagicMock()) == ["val"]
    scheme.plan_round(MagicMock(), round_index=1, pending=9 * DUMP_MAX_MOVES_PER_BATCH)
    assert scheme.load_eval_datums(MagicMock()) == []
    scheme.plan_round(MagicMock(), round_index=3, pending=DUMP_MAX_MOVES_PER_BATCH)
    assert scheme.load_eval_datums(MagicMock()) == ["val"]


def test_train_batch_is_shuffled(tmp_path, monkeypatch) -> None:
    store = MagicMock()
    store.fetch_unprocessed_train_batch.return_value = (list(range(100)), ["g1", "g2"])
    monkeypatch.setattr(DumpBaselineTraining, "_store", lambda *_a: store)
    datums, game_ids = _scheme(tmp_path).load_train_batch(MagicMock())
    assert sorted(datums) == list(range(100))
    assert datums != list(range(100))
    assert game_ids == ["g1", "g2"]


@pytest.mark.parametrize(("patience", "stops"), [(0, False), (2, True)])
def test_plateau_runs_one_settling_round(tmp_path, patience: int, stops: bool) -> None:
    scheme = _scheme(tmp_path, patience)
    pending = 50 * DUMP_MAX_MOVES_PER_BATCH
    scheme.plan_round(MagicMock(), round_index=0, pending=pending)
    for top1 in (0.40, 0.401, 0.399):
        scheme._note_score({"val_top1_overall": top1})
    assert not scheme.finished_early()
    scheme.plan_round(MagicMock(), round_index=10, pending=pending)
    assert scheme.finished_early() is stops
    assert scheme.epochs == (1 if stops else 2)


def test_round_settings_reach_the_shared_steps(tmp_path) -> None:
    scheme = _scheme(tmp_path)
    scheme.plan_round(MagicMock(), round_index=0, pending=50 * DUMP_MAX_MOVES_PER_BATCH)
    scheme.plan_round(MagicMock(), round_index=10, pending=40 * DUMP_MAX_MOVES_PER_BATCH)
    steps = {s.name: s for s in scheme_steps.build_training_scheme_steps(scheme)}
    train, score = steps["TrainModel"], steps["ScoreEvaluation"]

    process = MagicMock()
    process.receive.return_value = {"model_path": "m.keras", "metrics": {}}
    process.call.return_value = {"candidate_eval": _metrics(0.4), "parent_eval": None}
    context = PipelineContext()
    context.extras["train_datums"] = ["move"]
    train.process = process
    train.run(MagicMock(), context)
    assert process.submit.call_args.kwargs["epochs"] == 2
    assert process.submit.call_args.kwargs["learning_rate"] == 3e-4

    context.extras["eval_datums"] = ["val"]
    context.extras["parent"] = ModelHandle(
        key="v1", weights_uri="s3://v1", compatible=True, kind="dump_baseline"
    )
    score.process = process
    score.run(MagicMock(), context)
    assert process.call.call_args.kwargs["parent_weights_path"] is None


def test_learning_rate_reaches_the_trainer(monkeypatch) -> None:
    sent = MagicMock(return_value=({"metrics": {}}, b"model"))
    monkeypatch.setattr(remote_training, "_encode_batch", lambda *_a: (b"", {}))
    monkeypatch.setattr(remote_training, "_direct_inputs", lambda *_a: True)
    monkeypatch.setattr(remote_training, "_run_direct", sent)
    monkeypatch.setattr(remote_training, "_write_model", lambda _b: Path("m.keras"))
    remote_training.remote_fit(
        MagicMock(), MagicMock(), run_id="r", datums=[], parent_weights=None, learning_rate=3e-4
    )
    assert sent.call_args.args[2]["learning_rate"] == 3e-4

    trainer = MagicMock()
    trainer.return_value.fit.return_value = (object(), {})
    monkeypatch.setattr(
        "chess_teacher.pipelines.neural_network.model.board_encoder.HybridBoardTrainer", trainer
    )
    tf_worker.fit_model(datums=[], weights_path=None, learning_rate=3e-4)
    assert trainer.call_args.kwargs == {"learning_rate": 3e-4, "warm_learning_rate": 3e-4}


def test_scored_dump_round_is_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(MLflowTracker, "__init__", lambda *_a, **_k: None)
    monkeypatch.setattr(MLflowTracker, "log_training_run", lambda *_a, **_k: ("run", "s3://m"))
    monkeypatch.setattr(DumpBucketBaseline, "save_to_db", lambda *_a, **_k: None)
    saved = []
    monkeypatch.setattr(TrainingScore, "save_to_db", lambda self, *_a, **_k: saved.append(self))
    context = PipelineContext()
    context.extras[PIPELINE_RUN_ID_EXTRA] = "run"
    context.extras["trained_model_path"] = Path("m.keras")
    context.extras["candidate_eval"] = _metrics(0.4)
    scheme_steps.RecordCandidateStep(_scheme(tmp_path)).run(MagicMock(), context)
    assert saved[0].model_id == context.extras["candidate"].payload.id
