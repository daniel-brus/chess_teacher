"""Send a fit or score to the laptop and bring the ``.keras`` file back.

The batch is a versioned JSON document when the laptop advertises contracts.
An older laptop still receives a pickle, and that path still requires the same
build id. The worker has no storage credentials.
"""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path
from typing import Any

from chess_teacher.pipelines.neural_network.create_training_set import TrainingDatum
from chess_teacher.pipelines.neural_network.engine_batch import encode_batch
from chess_teacher.pipelines.neural_network.engine_contract import choose_contract
from chess_teacher.pipelines.neural_network.eval_metrics import EvalMetrics
from chess_teacher.pipelines.neural_network.training_slot import PartialTrainingError
from chess_teacher.utils.engine_worker.client import PRESIGN_TTL_S, EngineWorkerClient
from chess_teacher.utils.engine_worker.errors import EngineWorkerError
from chess_teacher.utils.object_storage.base import ObjectStorage

_PREFIX = "engine-worker"


def remote_fit(
    client: EngineWorkerClient,
    storage: ObjectStorage,
    *,
    run_id: str,
    datums: list[Any],
    parent_weights: Path | None,
) -> tuple[Path, dict[str, Any]]:
    """Fit on the laptop. Returns the downloaded model path and metrics."""
    batch_key, contract_fields = _store_batch(client, storage, f"{_PREFIX}/{run_id}/train", datums)
    parent_key = f"{_PREFIX}/{run_id}/parent.keras"
    model_key = f"{_PREFIX}/{run_id}/model.keras"
    parent_url = None
    if parent_weights is not None:
        storage.write_bytes(parent_key, parent_weights.read_bytes(), overwrite=True)
        parent_url = _require_get(storage, parent_key)
    payload = {
        "batch_url": _require_get(storage, batch_key),
        "parent_url": parent_url,
        "model_put_url": _require_put(storage, model_key),
        **contract_fields,
    }
    try:
        result = client.run("fit", payload, idempotency_key=f"{run_id}:fit")
    except EngineWorkerError as exc:
        raise PartialTrainingError(str(exc)) from exc
    metrics = result.get("metrics") if isinstance(result, dict) else None
    if not isinstance(metrics, dict):
        raise PartialTrainingError("fit did not return metrics")
    return _download_model(storage, model_key), metrics


def remote_score(
    client: EngineWorkerClient,
    storage: ObjectStorage,
    *,
    run_id: str,
    datums: list[Any],
    model_path: Path,
    parent_weights: Path | None,
) -> tuple[EvalMetrics | None, EvalMetrics | None]:
    batch_key, contract_fields = _store_batch(client, storage, f"{_PREFIX}/{run_id}/eval", datums)
    model_key = f"{_PREFIX}/{run_id}/candidate.keras"
    parent_key = f"{_PREFIX}/{run_id}/score-parent.keras"
    storage.write_bytes(model_key, model_path.read_bytes(), overwrite=True)
    parent_url = None
    if parent_weights is not None:
        storage.write_bytes(parent_key, parent_weights.read_bytes(), overwrite=True)
        parent_url = _require_get(storage, parent_key)
    payload = {
        "batch_url": _require_get(storage, batch_key),
        "model_url": _require_get(storage, model_key),
        "parent_url": parent_url,
        **contract_fields,
    }
    try:
        result = client.run("score", payload, idempotency_key=f"{run_id}:score")
    except EngineWorkerError as exc:
        raise PartialTrainingError(str(exc)) from exc
    if not isinstance(result, dict):
        raise PartialTrainingError("score did not return metrics")
    return _metrics(result.get("candidate_eval")), _metrics(result.get("parent_eval"))


def remote_score_weights(
    client: EngineWorkerClient,
    storage: ObjectStorage,
    *,
    run_id: str,
    datums: list[Any],
    weights_path: Path,
) -> EvalMetrics | None:
    batch_key, contract_fields = _store_batch(
        client, storage, f"{_PREFIX}/{run_id}/baseline-eval", datums
    )
    weights_key = f"{_PREFIX}/{run_id}/baseline.keras"
    storage.write_bytes(weights_key, weights_path.read_bytes(), overwrite=True)
    payload = {
        "batch_url": _require_get(storage, batch_key),
        "weights_url": _require_get(storage, weights_key),
        **contract_fields,
    }
    try:
        result = client.run(
            "score_weights",
            payload,
            idempotency_key=f"{run_id}:score_weights",
        )
    except EngineWorkerError as exc:
        raise PartialTrainingError(str(exc)) from exc
    if not isinstance(result, dict):
        raise PartialTrainingError("score_weights did not return metrics")
    return _metrics(result.get("metrics"))


def _store_batch(
    client: EngineWorkerClient,
    storage: ObjectStorage,
    key_stem: str,
    datums: list[Any],
) -> tuple[str, dict[str, int]]:
    chosen = choose_contract(client.health().get("contracts"))
    if chosen is None:
        client.assert_same_build()
        key = f"{key_stem}.pkl"
        _put_pickle(storage, key, datums)
        return key, {}
    key = f"{key_stem}.batch"
    rows = [datum for datum in datums if isinstance(datum, TrainingDatum)]
    if len(rows) != len(datums):
        raise PartialTrainingError("training batch contains a row that is not a TrainingDatum")
    storage.write_bytes(key, encode_batch(rows, chosen), overwrite=True)
    return key, {"batch_contract": chosen["batch"]}


def _put_pickle(storage: ObjectStorage, key: str, datums: list[Any]) -> None:
    storage.write_bytes(key, pickle.dumps(datums, protocol=4), overwrite=True)


def _require_get(storage: ObjectStorage, key: str) -> str:
    url = storage.presigned_get_url(key, expires_in=PRESIGN_TTL_S)
    if not url:
        raise PartialTrainingError(f"storage cannot presign GET for {key}")
    return url


def _require_put(storage: ObjectStorage, key: str) -> str:
    url = storage.presigned_put_url(key, expires_in=PRESIGN_TTL_S)
    if not url:
        raise PartialTrainingError(f"storage cannot presign PUT for {key}")
    return url


def _download_model(storage: ObjectStorage, key: str) -> Path:
    data = storage.read_bytes(key)
    if data is None:
        raise PartialTrainingError(f"fitted model missing at {key}")
    dest = Path(tempfile.mkdtemp(prefix="scheme_model_")) / "model.keras"
    dest.write_bytes(data)
    return dest


def _metrics(value: Any) -> EvalMetrics | None:
    if value is None:
        return None
    if isinstance(value, EvalMetrics):
        return value
    if not isinstance(value, dict):
        raise PartialTrainingError("score metrics were not an object")
    return EvalMetrics(**value)
