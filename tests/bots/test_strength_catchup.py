"""Newest unscored models are the ones a pipeline offers to the arena."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from chess_teacher.bots.strength_catchup import (
    PLATFORM_STRENGTH_LIMIT,
    USER_STRENGTH_LIMIT,
    select_baseline_targets,
    select_personal_targets,
)
from chess_teacher.bots.strength_steps import open_subject
from chess_teacher.utils.exception_utils import PipelineLockError
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult


@dataclass
class _Model:
    version: str
    trained_at: datetime
    model_uri: str | None
    user_id: str = "user-1"
    candidate: bool = True

    def looks_like_candidate_style(self) -> bool:
        return self.candidate


def _model(version: str, hour: int, *, uri: str | None = "s3://weights", candidate: bool = True):
    return _Model(
        version=version,
        trained_at=datetime(2026, 11, 1, hour),
        model_uri=uri,
        candidate=candidate,
    )


def test_platform_catchup_keeps_the_three_newest_unscored_models() -> None:
    models = [
        _model("v1", 1),
        _model("v2", 2, uri=None),
        _model("v3", 3, candidate=False),
        _model("v4", 4),
        _model("v5", 5),
        _model("v6", 6),
    ]
    specs = select_baseline_targets(
        models,  # type: ignore[arg-type]
        {"baseline:v6"},
        limit=PLATFORM_STRENGTH_LIMIT,
    )
    assert PLATFORM_STRENGTH_LIMIT == 3
    assert specs == ["baseline:v5", "baseline:v4", "baseline:v1"]


def test_user_catchup_keeps_two_personal_models() -> None:
    models = [_model("v1", 1), _model("v2", 2), _model("v3", 3)]
    specs = select_personal_targets(
        models,  # type: ignore[arg-type]
        set(),
        limit=USER_STRENGTH_LIMIT,
    )
    assert USER_STRENGTH_LIMIT == 2
    assert specs == ["personal:user-1:v3", "personal:user-1:v2"]


def test_open_subject_rejects_a_personal_spec_without_a_version() -> None:
    with pytest.raises(ValueError, match="personal:"):
        open_subject("personal:only-user", MagicMock(), seed=0)


def test_catchup_continues_after_a_failed_match_and_stops_on_a_lock(monkeypatch) -> None:
    from chess_teacher.bots import strength_catchup

    monkeypatch.setattr(strength_catchup, "get_db_client", lambda: MagicMock())
    monkeypatch.setattr(
        strength_catchup,
        "_unscored_specs",
        lambda *_args, **_kwargs: ["baseline:v3", "baseline:v2", "baseline:v1"],
    )
    played: list[str] = []
    outcomes: list[object] = [
        MagicMock(result=PipelineResult.FAILURE),
        PipelineLockError("locked"),
    ]

    def play(request):
        played.append(request.subject_spec)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(strength_catchup, "run_baseline_strength_pipeline", play)
    strength_catchup.run_strength_catchup(user_id=None, limit=3)
    assert played == ["baseline:v3", "baseline:v2"]
