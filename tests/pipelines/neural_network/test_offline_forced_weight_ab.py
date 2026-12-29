"""Forced-weight A/B orchestration. The two trainers are fakes."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from chess_teacher.pipelines.neural_network.offline import offline_forced_weight_ab as forced
from chess_teacher.pipelines.neural_network.training.eval_metrics import EvalMetrics


def test_parents_must_be_a_pair(tmp_path) -> None:
    missing = tmp_path / "missing.keras"
    present = tmp_path / "present.keras"
    present.write_text("w", encoding="utf-8")
    assert forced.run_forced_weight_ab(**_kwargs(parent_off=missing, parent_on=present)) == 1
    assert forced.run_forced_weight_ab(**_kwargs(parent_off=present, parent_on=None)) == 1


def test_small_validation_set_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, val_size=2)
    assert forced.run_forced_weight_ab(**_kwargs()) == 1


def test_caught_up_queue_returns_one(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, pending=[0])
    assert forced.run_forced_weight_ab(**_kwargs(reset_queue=True)) == 1


def test_empty_batch_and_unmarked_rows_fail(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20], batch=([], []))
    assert forced.run_forced_weight_ab(**_kwargs(output_dir=tmp_path)) == 2
    _install(monkeypatch, pending=[20, 19], marked=0)
    assert forced.run_forced_weight_ab(**_kwargs(output_dir=tmp_path)) == 2


def test_pending_count_must_fall(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20, 20])
    assert forced.run_forced_weight_ab(**_kwargs(output_dir=tmp_path)) == 2


def test_a_short_curve_returns_three(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20, 0])
    code = forced.run_forced_weight_ab(**_kwargs(output_dir=tmp_path, max_rounds=2))
    assert code == 3
    assert (tmp_path / "val_curve.jsonl").is_file()
    row = json.loads((tmp_path / "val_curve.jsonl").read_text(encoding="utf-8"))
    assert row["train_n"] == 1


def test_a_full_curve_returns_zero(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20, 10])
    assert forced.run_forced_weight_ab(**_kwargs(output_dir=tmp_path, max_rounds=1)) == 0


def test_main_forwards_parents(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    seen: dict[str, object] = {}
    off = tmp_path / "off.keras"
    on = tmp_path / "on.keras"
    off.write_text("a", encoding="utf-8")
    on.write_text("b", encoding="utf-8")

    def run(**kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(forced, "run_forced_weight_ab", run)
    assert (
        forced.main([
            "--encoder",
            "hybrid",
            "--parent-off",
            str(off),
            "--parent-on",
            str(on),
            "--start-round",
            "2",
        ])
        == 0
    )
    assert seen["encoder"] == "hybrid"
    assert seen["start_round"] == 2
    assert seen["parent_off"] == str(off)


def _kwargs(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "split_version": "v1",
        "full_val": False,
        "val_limit": 10,
        "max_rounds": 1,
        "min_new_moves": 1,
        "batch_limit": 5,
        "epochs": 1,
        "style_disagree_boost": 1.0,
        "style_disagree_scale": 1.0,
        "forced_scale_pawns": 0.5,
        "output_dir": None,
        "reset_queue": False,
        "encoder": "mlp",
    }
    kwargs.update(overrides)
    return kwargs


def _metrics() -> EvalMetrics:
    return EvalMetrics(
        top1_overall=0.4,
        top3_overall=0.7,
        top1_sf_agree=0.8,
        top3_sf_agree=0.9,
        top1_sf_disagree=0.2,
        top3_sf_disagree=0.3,
        top1_overall_weighted=0.4,
        n_eval=10,
        n_dropped=0,
        n_sf_agree=6,
        n_sf_disagree=4,
        sf_disagree_frac=0.4,
    )


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    val_size: int = 10,
    pending: list[int] | None = None,
    batch: tuple[list[object], list[str]] | None = None,
    marked: int = 1,
) -> None:
    monkeypatch.setattr(forced, "get_db_client", lambda: MagicMock())
    monkeypatch.setattr(forced, "get_split_registry", lambda *_a, **_k: _registry(marked))
    monkeypatch.setattr(forced, "load_registry_val_datums", lambda *_a, **_k: [object()] * val_size)
    monkeypatch.setattr(
        forced,
        "pack_datums_for_eval",
        lambda _val: SimpleNamespace(n_input=val_size, kept_datums=[object()] * val_size),
    )
    monkeypatch.setattr(forced, "evaluate_packed", lambda *_a, **_k: _metrics())
    monkeypatch.setattr(forced, "TrainingDataStore", lambda _db: _Store(pending or [20, 10], batch))
    monkeypatch.setattr(forced, "_make_trainers", lambda **_kwargs: (_Trainer(), _Trainer(), _save))


class _Trainer:
    def fit(self, datums: list[object], weights_path: object = None) -> tuple[object, None]:
        del datums, weights_path
        return object(), None


def _save(model: object, path) -> None:
    del model
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("weights", encoding="utf-8")


class _Store:
    def __init__(self, pending: list[int], batch: tuple[list[object], list[str]] | None) -> None:
        self._pending = list(pending)
        self._batch = batch or ([object()], ["game-1"])

    def count_unprocessed_train(self, *, split_version: str) -> int:
        del split_version
        if not self._pending:
            return 0
        return self._pending.pop(0)

    def fetch_unprocessed_train_batch(self, *, split_version: str, limit: int):
        del split_version, limit
        return self._batch


def _registry(marked: int):
    registry = MagicMock()
    registry.mark_processed.return_value = marked
    registry.clear_processed.return_value = 4
    return registry
