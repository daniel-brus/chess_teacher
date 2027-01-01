"""Send a fit or score to the laptop and bring the ``.keras`` file back.

The batch is a versioned JSON document when the laptop advertises contracts.
An older laptop still receives a pickle, and that path still requires the same
build id. The worker has no storage credentials.

When the laptop advertises direct inputs, the VPS posts the batch and weights
to the laptop and reads the fitted model back from that same connection.
Otherwise the older path parks those bytes in object storage.
"""

from __future__ import annotations

import pickle
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chess_teacher.pipelines.neural_network.data.create_training_set import TrainingDatum
from chess_teacher.pipelines.neural_network.training.eval_metrics import EvalMetrics
from chess_teacher.pipelines.neural_network.training.training_slot import PartialTrainingError
from chess_teacher.pipelines.neural_network.worker.engine_batch import encode_batch
from chess_teacher.pipelines.neural_network.worker.engine_contract import choose_contract
from chess_teacher.utils.engine_worker.client import PRESIGN_TTL_S, EngineWorkerClient
from chess_teacher.utils.engine_worker.errors import (
    EngineWorkerError,
    EngineWorkerUnreachableError,
)
from chess_teacher.utils.object_storage.base import ObjectStorage

_PREFIX = "engine-worker"
_TRANSFER_ATTEMPTS = 3
_TRANSFER_RETRY_S = 2.0
_STARTED = frozenset({"queued", "running", "succeeded"})


def remote_fit(
    client: EngineWorkerClient,
    storage: ObjectStorage,
    *,
    run_id: str,
    datums: list[Any],
    parent_weights: Path | None,
    parent_uri: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Fit on the laptop. Returns the downloaded model path and metrics."""
    batch, contract_fields = _encode_batch(client, datums)
    parent = _weight_bytes(storage, weights_uri=parent_uri, weights_path=parent_weights)
    fit_fields: dict[str, Any] = dict(contract_fields)
    if epochs is not None:
        fit_fields["epochs"] = epochs
    if batch_size is not None:
        fit_fields["batch_size"] = batch_size
    if learning_rate is not None:
        fit_fields["learning_rate"] = learning_rate
    if _direct_inputs(client):
        inputs = {"batch": batch}
        if parent is not None:
            inputs["parent"] = parent
        result, model = _run_direct(
            client,
            "fit",
            fit_fields,
            inputs,
            idempotency_key=f"{run_id}:fit",
            want_model=True,
        )
        metrics = result.get("metrics") if isinstance(result, dict) else None
        if not isinstance(metrics, dict) or model is None:
            raise PartialTrainingError("fit did not return metrics")
        return _write_model(model), metrics

    batch_key, contract_fields = _store_encoded(
        storage, f"{_PREFIX}/{run_id}/train", batch, contract_fields
    )
    parent_key = f"{_PREFIX}/{run_id}/parent.keras"
    model_key = f"{_PREFIX}/{run_id}/model.keras"
    parent_url = _weights_download_url(
        storage,
        copy_key=parent_key,
        weights_uri=parent_uri,
        weights_path=parent_weights,
    )
    payload = {
        "batch_url": _require_get(storage, batch_key),
        "parent_url": parent_url,
        "model_put_url": _require_put(storage, model_key),
        **fit_fields,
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
    parent_uri: str | None = None,
) -> tuple[EvalMetrics | None, EvalMetrics | None]:
    batch, contract_fields = _encode_batch(client, datums)
    parent = _weight_bytes(storage, weights_uri=parent_uri, weights_path=parent_weights)
    if _direct_inputs(client):
        inputs = {"batch": batch, "model": model_path.read_bytes()}
        if parent is not None:
            inputs["parent"] = parent
        result, _model = _run_direct(
            client,
            "score",
            contract_fields,
            inputs,
            idempotency_key=f"{run_id}:score",
            want_model=False,
        )
        if not isinstance(result, dict):
            raise PartialTrainingError("score did not return metrics")
        return _metrics(result.get("candidate_eval")), _metrics(result.get("parent_eval"))

    batch_key, contract_fields = _store_encoded(
        storage, f"{_PREFIX}/{run_id}/eval", batch, contract_fields
    )
    model_key = f"{_PREFIX}/{run_id}/candidate.keras"
    parent_key = f"{_PREFIX}/{run_id}/score-parent.keras"
    storage.write_bytes(model_key, model_path.read_bytes(), overwrite=True)
    parent_url = _weights_download_url(
        storage,
        copy_key=parent_key,
        weights_uri=parent_uri,
        weights_path=parent_weights,
    )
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
    weights_path: Path | None,
    weights_uri: str | None = None,
) -> EvalMetrics | None:
    batch, contract_fields = _encode_batch(client, datums)
    weights = _weight_bytes(storage, weights_uri=weights_uri, weights_path=weights_path)
    if weights is None:
        raise PartialTrainingError("score_weights requires model weights")
    if _direct_inputs(client):
        result, _model = _run_direct(
            client,
            "score_weights",
            contract_fields,
            {"batch": batch, "weights": weights},
            idempotency_key=f"{run_id}:score_weights",
            want_model=False,
        )
        if not isinstance(result, dict):
            raise PartialTrainingError("score_weights did not return metrics")
        return _metrics(result.get("metrics"))

    batch_key, contract_fields = _store_encoded(
        storage, f"{_PREFIX}/{run_id}/eval", batch, contract_fields
    )
    weights_key = f"{_PREFIX}/{run_id}/baseline.keras"
    weights_url = _weights_download_url(
        storage,
        copy_key=weights_key,
        weights_uri=weights_uri,
        weights_path=weights_path,
    )
    if weights_url is None:
        raise PartialTrainingError("score_weights requires model weights")
    payload = {
        "batch_url": _require_get(storage, batch_key),
        "weights_url": weights_url,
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


def _direct_inputs(client: EngineWorkerClient) -> bool:
    return bool(client.health().get("direct_inputs"))


def _run_direct(
    client: EngineWorkerClient,
    op: str,
    contract_fields: dict[str, Any],
    inputs: dict[str, bytes],
    *,
    idempotency_key: str,
    want_model: bool,
) -> tuple[Any, bytes | None]:
    payload = {"direct_inputs": True, **contract_fields}
    try:
        submitted = client.submit(op, payload, idempotency_key=idempotency_key)
        job_id = str(submitted["job_id"])
        if submitted.get("state") == "waiting_inputs":
            for name, data in inputs.items():
                _retry_unreachable(_upload(client, job_id, name, data))
            _start_job(client, job_id)
        deadline = 6 * 60 * 60
        result = client.wait(job_id, deadline_s=deadline)
        model = _retry_unreachable(_read_model(client, job_id)) if want_model else None
    except EngineWorkerError as exc:
        raise PartialTrainingError(str(exc)) from exc
    return result, model


def _upload(client: EngineWorkerClient, job_id: str, name: str, data: bytes) -> Callable[[], None]:
    def send() -> None:
        client.put_input(job_id, name, data)

    return send


def _read_model(client: EngineWorkerClient, job_id: str) -> Callable[[], bytes]:
    def read() -> bytes:
        return client.model_bytes(job_id)

    return read


def _retry_unreachable(action: Callable[[], Any]) -> Any:
    """Retry a dropped transfer twice. A rejection is not retried."""
    last: EngineWorkerUnreachableError | None = None
    for attempt in range(_TRANSFER_ATTEMPTS):
        try:
            return action()
        except EngineWorkerUnreachableError as exc:
            last = exc
            if attempt + 1 == _TRANSFER_ATTEMPTS:
                raise
            time.sleep(_TRANSFER_RETRY_S)
    raise last or EngineWorkerUnreachableError("transfer failed")


def _start_call(client: EngineWorkerClient, job_id: str) -> Callable[[], None]:
    def start() -> None:
        client.start(job_id)

    return start


def _start_job(client: EngineWorkerClient, job_id: str) -> None:
    """Start the job. If the reply is lost, keep going when the laptop already started."""
    try:
        _retry_unreachable(_start_call(client, job_id))
    except EngineWorkerUnreachableError:
        state = str(client.job(job_id).get("state") or "")
        if state not in _STARTED:
            raise


def _encode_batch(
    client: EngineWorkerClient,
    datums: list[Any],
) -> tuple[bytes, dict[str, int]]:
    chosen = choose_contract(client.health().get("contracts"))
    if chosen is None:
        client.assert_same_build()
        return pickle.dumps(datums, protocol=4), {}
    rows = [datum for datum in datums if isinstance(datum, TrainingDatum)]
    if len(rows) != len(datums):
        raise PartialTrainingError("training batch contains a row that is not a TrainingDatum")
    return encode_batch(rows, chosen), {"batch_contract": chosen["batch"]}


def _store_encoded(
    storage: ObjectStorage,
    key_stem: str,
    batch: bytes,
    contract_fields: dict[str, int],
) -> tuple[str, dict[str, int]]:
    suffix = ".batch" if contract_fields else ".pkl"
    key = f"{key_stem}{suffix}"
    storage.write_bytes(key, batch, overwrite=True)
    return key, contract_fields


def _weight_bytes(
    storage: ObjectStorage,
    *,
    weights_uri: str | None,
    weights_path: Path | None,
) -> bytes | None:
    if weights_path is not None and weights_path.is_file():
        return weights_path.read_bytes()
    if not weights_uri:
        return None
    from chess_teacher.pipelines.neural_network.training.mlflow_utils import MLflowTracker

    resolved = MLflowTracker().download_keras_weights(weights_uri)
    if resolved is None or not resolved.is_file():
        return None
    return resolved.read_bytes()


def _weights_download_url(
    storage: ObjectStorage,
    *,
    copy_key: str,
    weights_uri: str | None,
    weights_path: Path | None,
) -> str | None:
    """Presign weights already in the bucket. Copy only when that URI cannot be signed."""
    if weights_uri:
        from chess_teacher.pipelines.neural_network.model.keras_weights import (
            presign_keras_weights_url,
        )

        signed = presign_keras_weights_url(
            weights_uri,
            expires_in=PRESIGN_TTL_S,
            storage=storage,
        )
        if signed:
            return signed
        from chess_teacher.pipelines.neural_network.training.mlflow_utils import MLflowTracker

        weights_path = MLflowTracker().download_keras_weights(weights_uri)
    if weights_path is None:
        return None
    storage.write_bytes(copy_key, weights_path.read_bytes(), overwrite=True)
    return _require_get(storage, copy_key)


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
    return _write_model(data)


def _write_model(data: bytes) -> Path:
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
