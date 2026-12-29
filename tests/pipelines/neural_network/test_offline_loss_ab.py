"""Loss A/B orchestration. Trainers and the database are fakes; the round rules are real."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest

from chess_teacher.pipelines.neural_network.offline import offline_loss_ab as loss_ab


class _Datum:
    def __init__(self, fen: str) -> None:
        self.fen_before = fen
        self.ply = 4


def test_curve_file_appends_json(tmp_path) -> None:
    path = tmp_path / "nested" / "curve.jsonl"
    loss_ab._append_curve_jsonl(path, {"round": 1})
    loss_ab._append_curve_jsonl(path, {"round": 2})
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"round": 1}, {"round": 2}]


def test_slice_selector_marks_small_and_king_pawn_positions() -> None:
    start = chess.STARTING_FEN
    kings = "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1"
    packed = SimpleNamespace(kept_datums=[_Datum(start), _Datum(kings)])
    selected = loss_ab._slice_selectors(packed)
    assert selected["all"].tolist() == [True, True]
    assert selected["pieces_le_6"].tolist() == [False, True]
    assert selected["kings_pawns"].tolist() == [False, True]


def test_tiny_slice_is_not_scored() -> None:
    packed = SimpleNamespace(
        mask=np.ones((2, 2)),
        labels=np.zeros(2),
        feats=np.zeros((2, 2, 2)),
        kept_datums=[_Datum(chess.STARTING_FEN), _Datum(chess.STARTING_FEN)],
        max_candidates=2,
    )
    assert (
        loss_ab._metrics_on_selector(
            logits=np.zeros((2, 2)),
            packed=packed,
            selector=np.asarray([True, False]),
        )
        is None
    )


def test_save_fn_follows_the_encoder() -> None:
    assert loss_ab._save_fn("hybrid") == loss_ab.HybridBoardTrainer.save
    assert loss_ab._save_fn("mlp") == loss_ab.BaselineTrainer.save


def test_unknown_or_empty_loss_kinds_stop() -> None:
    kwargs = _run_kwargs(loss_kinds=[])
    assert loss_ab.run_loss_ab(**kwargs) == 1
    kwargs["loss_kinds"] = ["nope"]
    assert loss_ab.run_loss_ab(**kwargs) == 1


def test_small_validation_set_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, val_size=3)
    assert loss_ab.run_loss_ab(**_run_kwargs()) == 1


def test_round_stops_when_the_queue_is_caught_up(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[0])
    assert loss_ab.run_loss_ab(**_run_kwargs(output_dir=tmp_path, reset_queue=True)) == 0


def test_empty_batch_and_unmarked_rows_fail(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20], batch=([], []))
    assert loss_ab.run_loss_ab(**_run_kwargs(output_dir=tmp_path)) == 2
    _install(monkeypatch, pending=[20, 19], marked=0)
    assert loss_ab.run_loss_ab(**_run_kwargs(output_dir=tmp_path)) == 2


def test_pending_count_must_fall(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20, 20])
    assert loss_ab.run_loss_ab(**_run_kwargs(output_dir=tmp_path)) == 2


def test_one_round_writes_the_curve(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install(monkeypatch, pending=[20, 10])
    assert loss_ab.run_loss_ab(**_run_kwargs(output_dir=tmp_path, encoder="mlp")) == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "val_curve.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["train_n"] == 1
    assert rows[0]["pending_before"] == 20
    assert rows[0]["pending_after"] == 10


def test_main_forwards_the_parsed_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def run(**kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(loss_ab, "run_loss_ab", run)
    assert loss_ab.main(["--loss-kinds", "sparse, soft", "--encoder", "mlp", "--limit", "10"]) == 0
    assert seen["loss_kinds"] == ["sparse", "soft"]
    assert seen["encoder"] == "mlp"
    assert seen["val_limit"] == 50


def _run_kwargs(**overrides: object) -> dict[str, object]:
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
        "loss_kinds": ["sparse", "soft"],
        "soft_temperature_pawns": 1.0,
        "sf_mix_alpha": 0.0,
        "output_dir": None,
        "reset_queue": False,
        "encoder": "hybrid",
    }
    kwargs.update(overrides)
    return kwargs


def _overall() -> dict[str, object]:
    return {
        "top1_overall": 0.4,
        "top3_overall": 0.7,
        "top1_overall_weighted": 0.4,
        "n_eval": 10,
        "n_dropped": 0,
        "n_sf_agree": 6,
        "n_sf_disagree": 4,
        "sf_disagree_frac": 0.4,
        "top1_sf_agree": 0.8,
        "top3_sf_agree": 0.9,
        "top1_sf_disagree": 0.2,
        "top3_sf_disagree": 0.3,
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    val_size: int = 10,
    pending: list[int] | None = None,
    batch: tuple[list[object], list[str]] | None = None,
    marked: int = 1,
) -> None:
    monkeypatch.setattr(loss_ab, "get_db_client", lambda: MagicMock())
    monkeypatch.setattr(loss_ab, "get_split_registry", lambda *_a, **_k: _registry(marked))
    monkeypatch.setattr(
        loss_ab, "load_registry_val_datums", lambda *_a, **_k: [object()] * val_size
    )
    monkeypatch.setattr(
        loss_ab,
        "pack_datums_for_eval",
        lambda _val: SimpleNamespace(n_input=val_size, kept_datums=[object()] * val_size),
    )
    monkeypatch.setattr(
        loss_ab, "TrainingDataStore", lambda _db: _store(pending or [20, 10], batch)
    )
    monkeypatch.setattr(loss_ab, "_make_trainer", lambda **_kwargs: _Trainer())
    monkeypatch.setattr(
        loss_ab,
        "_metrics_bundle",
        lambda *_a, **_k: {"all": _overall(), "pieces_le_6": None, "kings_pawns": _overall()},
    )
    monkeypatch.setattr(loss_ab, "_save_fn", lambda _encoder: _save)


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


def _store(pending: list[int], batch: tuple[list[object], list[str]] | None) -> _Store:
    return _Store(pending, batch)


def _registry(marked: int):
    registry = MagicMock()
    registry.mark_processed.return_value = marked
    registry.clear_processed.return_value = 4
    return registry
