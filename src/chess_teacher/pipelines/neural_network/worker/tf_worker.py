"""Child interpreter for production hybrid-model training and evaluation.

Stdout is the pickle protocol. Logging and ``print`` go to stderr, which the
pipeline process already inherits.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chess_teacher.pipelines.neural_network.data.create_training_set import TrainingDatum
    from chess_teacher.pipelines.neural_network.training.eval_metrics import EvalMetrics


def fit_model(
    *,
    datums: list[TrainingDatum],
    weights_path: Path | None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
) -> dict[str, Any]:
    """Fit the active hybrid board-state model and return its file and metrics."""
    from chess_teacher.pipelines.neural_network.model.board_encoder import HybridBoardTrainer

    trainer_kwargs: dict[str, Any] = {}
    if epochs is not None:
        trainer_kwargs["epochs"] = epochs
    if batch_size is not None:
        trainer_kwargs["batch_size"] = batch_size
    if learning_rate is not None:
        # An explicit rate applies whether or not parent weights load.
        trainer_kwargs["learning_rate"] = learning_rate
        trainer_kwargs["warm_learning_rate"] = learning_rate
    model, metrics = HybridBoardTrainer(**trainer_kwargs).fit(datums, weights_path=weights_path)
    out_path = Path(tempfile.mkdtemp(prefix="scheme_model_")) / "model.keras"
    HybridBoardTrainer.save(model, out_path)
    return {"model_path": str(out_path), "metrics": metrics}


def score_model(
    *,
    model_path: Path,
    parent_weights_path: Path | None,
    datums: list[TrainingDatum],
) -> dict[str, EvalMetrics | None]:
    """Score the saved candidate and, when present, the parent weights."""
    _release_keras_graphs()
    from chess_teacher.pipelines.neural_network.model.train import load_candidate_style_keras
    from chess_teacher.pipelines.neural_network.training.eval_metrics import score_models_on_datums

    models: dict[str, Any] = {
        "candidate": load_candidate_style_keras(Path(model_path), compile_model=False),
    }
    if parent_weights_path is not None:
        models["parent"] = load_candidate_style_keras(
            Path(parent_weights_path),
            compile_model=False,
        )
    scored = score_models_on_datums(models, datums)
    return {
        "candidate_eval": scored["candidate"],
        "parent_eval": scored.get("parent"),
    }


def score_weights(
    *,
    weights_path: Path,
    datums: list[TrainingDatum],
) -> EvalMetrics | None:
    """Score one weights file. Used for a parent baseline that is not the training parent."""
    if not datums:
        return None
    _release_keras_graphs()
    from chess_teacher.pipelines.neural_network.model.train import load_candidate_style_keras
    from chess_teacher.pipelines.neural_network.training.eval_metrics import evaluate_datums

    model = load_candidate_style_keras(Path(weights_path), compile_model=False)
    return evaluate_datums(model, datums)


def _release_keras_graphs() -> None:
    """Drop graphs left by the previous op so the next load does not stack on them.

    The allocator still belongs to this process. Exiting the process is what
    returns that memory to the host.
    """
    if "tensorflow" not in sys.modules:
        return
    from tensorflow.keras import backend as keras_backend  # type: ignore[import-untyped]

    keras_backend.clear_session()


def main() -> None:
    """Serve fit and score until the parent asks the process to exit."""
    protocol_out = sys.stdout.buffer
    sys.stdout = sys.stderr
    from chess_teacher.utils.pipeline_utils.step_process import serve

    serve(
        {"fit": fit_model, "score": score_model, "score_weights": score_weights},
        protocol_out,
    )


if __name__ == "__main__":
    main()
