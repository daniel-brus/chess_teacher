"""Play preset listing respects candidate_style feat-dim gate."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from chess_teacher.bots.presets import (
    list_baseline_presets,
    reset_baseline_presets_cache_for_tests,
)
from chess_teacher.pipelines.neural_network.data.models import (
    BaselineModel,
    BaselineModelStatus,
)
from chess_teacher.pipelines.neural_network.model.candidate_eval import (
    MAX_CANDIDATES,
    MOVE_FEAT_DIM,
)


@pytest.fixture(autouse=True)
def _clear_baseline_preset_cache() -> None:
    reset_baseline_presets_cache_for_tests()
    yield
    reset_baseline_presets_cache_for_tests()


def _row(*, version: str, feat_dim: float | None, status: BaselineModelStatus) -> BaselineModel:
    metrics: dict[str, object] = {
        "head_candidate_style": 1.0,
        "max_candidates": float(MAX_CANDIDATES),
    }
    if feat_dim is not None:
        metrics["move_feat_dim"] = feat_dim
    return BaselineModel(
        id=f"id-{version}",
        version=version,
        status=status,
        trained_at=datetime.now(UTC),
        model_uri=f"s3://models/{version}.keras",
        eval_metrics=json.dumps(metrics),
    )


def test_list_baseline_presets_skips_incompatible_feat_dim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        _row(version="v_old", feat_dim=22.0, status=BaselineModelStatus.PRODUCTION),
        _row(
            version="v_ok",
            feat_dim=float(MOVE_FEAT_DIM),
            status=BaselineModelStatus.ARCHIVED,
        ),
        _row(
            version="v_cand",
            feat_dim=float(MOVE_FEAT_DIM),
            status=BaselineModelStatus.CANDIDATE,
        ),
    ]
    monkeypatch.setattr(
        BaselineModel,
        "fetch_all_ordered",
        classmethod(lambda cls, db: rows),
    )
    presets = list_baseline_presets(MagicMock())
    keys = {p.key for p in presets}
    assert "baseline:v_ok" in keys
    assert "baseline:v_old" not in keys
    assert "baseline:v_cand" not in keys  # candidates not playable on Play


def test_list_baseline_presets_uses_cache_until_force_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def _fetch(_cls: type[BaselineModel], _db: object) -> list[BaselineModel]:
        calls["n"] += 1
        return [
            _row(
                version="v_ok",
                feat_dim=float(MOVE_FEAT_DIM),
                status=BaselineModelStatus.PRODUCTION,
            )
        ]

    monkeypatch.setattr(BaselineModel, "fetch_all_ordered", classmethod(_fetch))
    db = MagicMock()
    first = list_baseline_presets(db)
    second = list_baseline_presets(db)
    assert calls["n"] == 1
    assert first[0].key == second[0].key

    refreshed = list_baseline_presets(db, force_refresh=True)
    assert calls["n"] == 2
    assert refreshed[0].key == "baseline:v_ok"
