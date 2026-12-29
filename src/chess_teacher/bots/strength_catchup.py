"""Score a few of the newest playable models that have no arena rating yet.

The platform nightly job and each user pipeline call this after training.
One model is one strength run, so a later failure keeps ratings already stored.
A failed match is logged and does not fail training or promotion.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Protocol

from chess_teacher.bots.strength_steps import (
    StrengthRequest,
    run_baseline_strength_pipeline,
)
from chess_teacher.pipelines.neural_network.data.models import (
    BaselineModel,
    PersonalModel,
    StrengthRating,
)
from chess_teacher.utils.db.client import DatabaseClient, get_db_client
from chess_teacher.utils.exception_utils import PipelineLockError
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult

logger = get_logger()


class _PlayableModel(Protocol):
    @property
    def version(self) -> str: ...

    @property
    def trained_at(self) -> datetime: ...

    @property
    def model_uri(self) -> str | None: ...

    def looks_like_candidate_style(self) -> bool: ...


# One model is about fifteen minutes. Three fits the nightly platform job.
# User jobs share a small machine, so each user run scores fewer.
PLATFORM_STRENGTH_LIMIT = 3
USER_STRENGTH_LIMIT = 2
DEFAULT_STRENGTH_ANCHOR_ELO = 1500


def baseline_subject_spec(version: str) -> str:
    return f"baseline:{version}"


def personal_subject_spec(user_id: str, version: str) -> str:
    return f"personal:{user_id}:{version}"


def select_baseline_targets(
    models: Sequence[BaselineModel],
    scored_bot_ids: set[str],
    *,
    limit: int,
) -> list[str]:
    """Newest playable platform models that have no strength rating yet."""
    return _select_targets(
        models,
        scored_bot_ids,
        spec_for=lambda model: baseline_subject_spec(model.version),
        limit=limit,
    )


def select_personal_targets(
    models: Sequence[PersonalModel],
    scored_bot_ids: set[str],
    *,
    limit: int,
) -> list[str]:
    """Newest playable models for one user that have no strength rating yet."""
    return _select_targets(
        models,
        scored_bot_ids,
        spec_for=lambda model: personal_subject_spec(model.user_id, model.version),
        limit=limit,
    )


def run_strength_catchup(*, user_id: str | None, limit: int) -> None:
    """Play up to ``limit`` unscored models. ``user_id`` none is the platform set."""
    if limit < 1:
        return
    try:
        db_client = get_db_client()
        specs = _unscored_specs(db_client, user_id=user_id, limit=limit)
    except Exception:
        logger.exception(
            "Strength catch-up could not list models user=%s",
            user_id,
        )
        return
    if not specs:
        logger.info("Strength catch-up found nothing to score user=%s", user_id)
        return
    logger.info(
        "Strength catch-up user=%s limit=%s targets=%s",
        user_id,
        limit,
        specs,
    )
    for spec in specs:
        if not _score_one(spec):
            return


def _score_one(spec: str) -> bool:
    """Return False when later models in this pass should not start."""
    request = StrengthRequest(
        subject_spec=spec,
        anchor_elo=DEFAULT_STRENGTH_ANCHOR_ELO,
    )
    try:
        result = run_baseline_strength_pipeline(request)
    except PipelineLockError:
        logger.warning(
            "Strength catch-up stopped; a strength run is already locked subject=%s",
            spec,
        )
        return False
    except Exception:
        logger.exception("Strength catch-up failed subject=%s", spec)
        return True
    if result.result != PipelineResult.SUCCESS:
        logger.warning(
            "Strength catch-up subject=%s result=%s",
            spec,
            result.result.value,
        )
    return True


def _unscored_specs(
    db_client: DatabaseClient,
    *,
    user_id: str | None,
    limit: int,
) -> list[str]:
    scored = {row.bot_id for row in StrengthRating.fetch_all_from_db(db_client)}
    if user_id is None:
        return select_baseline_targets(
            BaselineModel.fetch_all_ordered(db_client),
            scored,
            limit=limit,
        )
    return select_personal_targets(
        PersonalModel.rows_for_user(db_client, user_id),
        scored,
        limit=limit,
    )


def _select_targets[ModelT: _PlayableModel](
    models: Sequence[ModelT],
    scored_bot_ids: set[str],
    *,
    spec_for: Callable[[ModelT], str],
    limit: int,
) -> list[str]:
    if limit < 1:
        return []
    playable = [model for model in models if model.model_uri and model.looks_like_candidate_style()]
    playable.sort(key=lambda model: (model.trained_at, model.version), reverse=True)
    specs: list[str] = []
    for model in playable:
        spec = spec_for(model)
        if spec in scored_bot_ids:
            continue
        specs.append(spec)
        if len(specs) >= limit:
            break
    return specs
