"""Viewer-scoped training scores and model lineage for the Training page.

The page shows the platform baseline to every logged-in user, plus that
user's personal models. Other users' models stay out of the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from chess_teacher.pipelines.neural_network.data.models import (
    BaselineModel,
    BaselineModelStatus,
    PersonalModel,
    StrengthRating,
    TrainingState,
)
from chess_teacher.pipelines.neural_network.training.training_scores import TrainingScore
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.general_utils import generate_ident_is_literal

_PERSONAL_PARENT_KIND = "personal"
_BASELINE_PARENT_KIND = "baseline"


class SubjectKind(StrEnum):
    BASELINE = "baseline"
    MINE = "mine"


class MetricKind(StrEnum):
    ELO = "elo"
    TOP1 = "top1"
    TOP3 = "top3"
    SF_MEAN = "sf_mean"
    SF_MEDIAN = "sf_median"


class SliceKind(StrEnum):
    OVERALL = "overall"
    AGREE = "agree"
    DISAGREE = "disagree"


class WeightKind(StrEnum):
    UNWEIGHTED = "unweighted"
    WEIGHTED = "weighted"


class ScoreAxis(StrEnum):
    ELO = "elo"
    ACCURACY = "accuracy"
    PAWNS = "pawns"


SUBJECT_OPTIONS: tuple[tuple[SubjectKind, str], ...] = (
    (SubjectKind.BASELINE, "Baseline"),
    (SubjectKind.MINE, "Mine"),
)
METRIC_OPTIONS: tuple[tuple[MetricKind, str], ...] = (
    (MetricKind.ELO, "Elo"),
    (MetricKind.TOP1, "Top-1"),
    (MetricKind.TOP3, "Top-3"),
    (MetricKind.SF_MEAN, "SF mean gap"),
    (MetricKind.SF_MEDIAN, "SF median gap"),
)
SLICE_OPTIONS: tuple[tuple[SliceKind, str], ...] = (
    (SliceKind.OVERALL, "Overall"),
    (SliceKind.AGREE, "Agree"),
    (SliceKind.DISAGREE, "Disagree"),
)
WEIGHT_OPTIONS: tuple[tuple[WeightKind, str], ...] = (
    (WeightKind.UNWEIGHTED, "Unweighted"),
    (WeightKind.WEIGHTED, "Weighted"),
)

_METRIC_ORDER: tuple[MetricKind, ...] = tuple(kind for kind, _label in METRIC_OPTIONS)
_SLICE_ORDER: tuple[SliceKind, ...] = tuple(kind for kind, _label in SLICE_OPTIONS)
_WEIGHT_ORDER: tuple[WeightKind, ...] = tuple(kind for kind, _label in WEIGHT_OPTIONS)

_TOPK_METRICS = frozenset({MetricKind.TOP1, MetricKind.TOP3})
_SUBJECT_LABEL = dict(SUBJECT_OPTIONS)
_METRIC_LABEL = dict(METRIC_OPTIONS)
_SLICE_LABEL = {
    SliceKind.OVERALL: "overall",
    SliceKind.AGREE: "agree",
    SliceKind.DISAGREE: "disagree",
}

_TOPK_FIELDS: dict[tuple[MetricKind, SliceKind, WeightKind], str] = {
    (MetricKind.TOP1, SliceKind.OVERALL, WeightKind.UNWEIGHTED): "val_top1",
    (MetricKind.TOP1, SliceKind.OVERALL, WeightKind.WEIGHTED): "val_top1_weighted",
    (MetricKind.TOP3, SliceKind.OVERALL, WeightKind.UNWEIGHTED): "val_top3",
    (MetricKind.TOP3, SliceKind.OVERALL, WeightKind.WEIGHTED): "val_top3_weighted",
    (MetricKind.TOP1, SliceKind.AGREE, WeightKind.UNWEIGHTED): "val_top1_agree",
    (MetricKind.TOP1, SliceKind.AGREE, WeightKind.WEIGHTED): "val_top1_agree_weighted",
    (MetricKind.TOP3, SliceKind.AGREE, WeightKind.UNWEIGHTED): "val_top3_agree",
    (MetricKind.TOP3, SliceKind.AGREE, WeightKind.WEIGHTED): "val_top3_agree_weighted",
    (MetricKind.TOP1, SliceKind.DISAGREE, WeightKind.UNWEIGHTED): "val_top1_disagree",
    (MetricKind.TOP1, SliceKind.DISAGREE, WeightKind.WEIGHTED): "val_top1_disagree_weighted",
    (MetricKind.TOP3, SliceKind.DISAGREE, WeightKind.UNWEIGHTED): "val_top3_disagree",
    (MetricKind.TOP3, SliceKind.DISAGREE, WeightKind.WEIGHTED): "val_top3_disagree_weighted",
}
_GAP_FIELDS: dict[tuple[MetricKind, WeightKind], str] = {
    (MetricKind.SF_MEAN, WeightKind.UNWEIGHTED): "sf_delta_mean_pawns",
    (MetricKind.SF_MEAN, WeightKind.WEIGHTED): "sf_delta_mean_pawns_weighted",
    (MetricKind.SF_MEDIAN, WeightKind.UNWEIGHTED): "sf_delta_median_pawns",
    (MetricKind.SF_MEDIAN, WeightKind.WEIGHTED): "sf_delta_median_pawns_weighted",
}

_STATUS_LABEL = {
    BaselineModelStatus.PRODUCTION: "Promoted",
    BaselineModelStatus.ARCHIVED: "Replaced",
    BaselineModelStatus.CANDIDATE: "Candidate",
}
_STATUS_KEY = {
    BaselineModelStatus.PRODUCTION: "promoted",
    BaselineModelStatus.ARCHIVED: "replaced",
    BaselineModelStatus.CANDIDATE: "candidate",
}


@dataclass(frozen=True)
class SeriesSelection:
    """Which score lines the chart draws. Every combination may be on at once."""

    subjects: frozenset[SubjectKind]
    metrics: frozenset[MetricKind]
    slices: frozenset[SliceKind]
    weights: frozenset[WeightKind]

    @classmethod
    def default(cls) -> SeriesSelection:
        return cls(
            subjects=frozenset({SubjectKind.BASELINE, SubjectKind.MINE}),
            metrics=frozenset({MetricKind.ELO, MetricKind.SF_MEAN}),
            slices=frozenset({SliceKind.OVERALL}),
            weights=frozenset({WeightKind.UNWEIGHTED}),
        )


@dataclass(frozen=True)
class TrainingProgress:
    baselines: tuple[BaselineModel, ...]
    personals: tuple[PersonalModel, ...]
    scores: tuple[TrainingScore, ...]
    model_tree_started_at: datetime | None = None
    ratings: tuple[StrengthRating, ...] = ()


@dataclass(frozen=True)
class ChartPoint:
    scored_at: datetime
    series: str
    value: float
    axis: ScoreAxis
    version: str
    status: str
    n_eval: int
    metric: str
    subject: str
    stderr: float | None = None


@dataclass(frozen=True)
class LineageNode:
    title: str
    meta: str
    status_key: str
    trained_at: datetime
    version: str
    parent_version: str | None
    parent_kind: str | None
    is_parent: bool = False


@dataclass(frozen=True)
class TrunkRow:
    """One baseline, with this user's personal chain beside it."""

    baseline: LineageNode
    branch: tuple[LineageNode, ...]


@dataclass(frozen=True)
class LineageLayout:
    trunk: tuple[TrunkRow, ...]
    unattached: tuple[LineageNode, ...]


def load_training_progress(db_client: DatabaseClient, user_id: str) -> TrainingProgress:
    """Baseline models, this user's personal models, and their score rows.

    When ``TrainingState.model_tree_started_at`` is set (nuclear ``--all``),
    models trained before that instant are omitted from scores and lineage.
    """
    cutoff = TrainingState.for_baseline(db_client).model_tree_started_at
    baselines = tuple(BaselineModel.fetch_all_ordered(db_client))
    personals = tuple(PersonalModel.rows_for_user(db_client, user_id))
    if cutoff is not None:
        baselines = tuple(model for model in baselines if model.trained_at >= cutoff)
        personals = tuple(model for model in personals if model.trained_at >= cutoff)
    where = (
        f"{generate_ident_is_literal('user_id', None)} OR "
        f"{generate_ident_is_literal('user_id', user_id)}"
    )
    scores = TrainingScore.fetch_all_from_db(
        db_client,
        where=where,
        order_by='"scored_at" ASC',
    )
    known = {model.id for model in baselines} | {model.id for model in personals}
    kept = tuple(
        score
        for score in scores
        if score.model_id in known and (score.user_id is None or score.user_id == user_id)
    )
    ratings = _ratings_for_models(
        StrengthRating.fetch_all_from_db(db_client, order_by='"computed_at" DESC'),
        user_id=user_id,
        baseline_versions={model.version for model in baselines},
        personal_versions={model.version for model in personals},
    )
    return TrainingProgress(
        baselines=baselines,
        personals=personals,
        scores=kept,
        model_tree_started_at=cutoff,
        ratings=ratings,
    )


def baseline_bot_id(version: str) -> str:
    return f"baseline:{version}"


def personal_bot_id(user_id: str, version: str) -> str:
    return f"personal:{user_id}:{version}"


def rating_by_bot_id(progress: TrainingProgress) -> dict[str, StrengthRating]:
    return {rating.bot_id: rating for rating in progress.ratings}


def format_arena_rating(rating: StrengthRating | None) -> str:
    if rating is None:
        return ""
    return f"{rating.elo:.0f} ± {rating.stderr:.0f}"


def arena_table_records(progress: TrainingProgress, user_id: str) -> list[dict[str, object]]:
    """One row per visible model, newest training first. Unrated models stay listed."""
    ratings = rating_by_bot_id(progress)
    rows: list[tuple[datetime, str, dict[str, object]]] = []
    for baseline in progress.baselines:
        rating = ratings.get(baseline_bot_id(baseline.version))
        rows.append((
            baseline.trained_at,
            baseline.version,
            _arena_row(
                "Baseline",
                baseline.version,
                baseline.status,
                baseline.trained_at,
                rating,
            ),
        ))
    for personal in progress.personals:
        rating = ratings.get(personal_bot_id(user_id, personal.version))
        rows.append((
            personal.trained_at,
            personal.version,
            _arena_row("Mine", personal.version, personal.status, personal.trained_at, rating),
        ))
    rows.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [record for _trained, _version, record in rows]


def _arena_row(
    kind: str,
    version: str,
    status: BaselineModelStatus,
    trained_at: datetime,
    rating: StrengthRating | None,
) -> dict[str, object]:
    return {
        "Model": f"{kind} {version}",
        "Status": _STATUS_LABEL.get(status, "Candidate"),
        "Trained": trained_at,
        "Elo": "" if rating is None else str(round(rating.elo)),
        "±": "" if rating is None else str(round(rating.stderr)),
        "Games": "" if rating is None else str(rating.games_used),
        "Against": "" if rating is None else _anchor_label(rating.anchor_set_id),
        "Scored": ""
        if rating is None
        else rating.computed_at.strftime("%Y-%m-%d %H:%M"),
    }


def _anchor_label(anchor_set_id: str) -> str:
    parts = []
    for anchor in anchor_set_id.split("+"):
        prefix = "stockfish:elo:"
        parts.append(anchor.removeprefix(prefix) if anchor.startswith(prefix) else anchor)
    return " then ".join(parts)


def _ratings_for_models(
    ratings: list[StrengthRating],
    *,
    user_id: str,
    baseline_versions: set[str],
    personal_versions: set[str],
) -> tuple[StrengthRating, ...]:
    """Keep the newest rating for each visible baseline or personal model."""
    wanted = {baseline_bot_id(version) for version in baseline_versions}
    wanted.update(personal_bot_id(user_id, version) for version in personal_versions)
    newest: dict[str, StrengthRating] = {}
    for rating in ratings:
        if rating.bot_id not in wanted:
            continue
        current = newest.get(rating.bot_id)
        if current is None or rating.computed_at > current.computed_at:
            newest[rating.bot_id] = rating
    return tuple(newest.values())


def series_label(
    subject: SubjectKind,
    metric: MetricKind,
    slice_kind: SliceKind | None,
    weight: WeightKind,
) -> str:
    parts = [_SUBJECT_LABEL[subject], _METRIC_LABEL[metric]]
    if metric in _TOPK_METRICS and slice_kind is not None:
        parts.append(_SLICE_LABEL[slice_kind])
    if weight is WeightKind.WEIGHTED:
        parts.append("weighted")
    return " · ".join(parts)


def chart_points(progress: TrainingProgress, selection: SeriesSelection) -> list[ChartPoint]:
    """Long-form points for the selected lines. Empty slices are omitted."""
    baselines = {model.id: model for model in progress.baselines}
    personals = {model.id: model for model in progress.personals}
    metrics = [metric for metric in _METRIC_ORDER if metric in selection.metrics]
    slices = [slice_kind for slice_kind in _SLICE_ORDER if slice_kind in selection.slices]
    weights = [weight for weight in _WEIGHT_ORDER if weight in selection.weights]
    points: list[ChartPoint] = []
    if MetricKind.ELO in selection.metrics:
        points.extend(_elo_points(progress, selection))
    score_metrics = [metric for metric in metrics if metric is not MetricKind.ELO]
    for score in progress.scores:
        subject = SubjectKind.BASELINE if score.user_id is None else SubjectKind.MINE
        if subject not in selection.subjects:
            continue
        model = _model_for_score(score, baselines, personals)
        if model is None:
            continue
        status = _STATUS_LABEL.get(model.status, "Candidate")
        for metric in score_metrics:
            for weight in weights:
                if metric in _TOPK_METRICS:
                    for slice_kind in slices:
                        value = _optional_float(
                            getattr(score, _TOPK_FIELDS[metric, slice_kind, weight])
                        )
                        if value is None:
                            continue
                        points.append(
                            _point(
                                score,
                                series_label(subject, metric, slice_kind, weight),
                                value,
                                ScoreAxis.ACCURACY,
                                status,
                                metric=_METRIC_LABEL[metric],
                                subject=_SUBJECT_LABEL[subject],
                            )
                        )
                    continue
                value = _optional_float(getattr(score, _GAP_FIELDS[metric, weight]))
                if value is None:
                    continue
                points.append(
                    _point(
                        score,
                        series_label(subject, metric, None, weight),
                        value,
                        ScoreAxis.PAWNS,
                        status,
                        metric=_METRIC_LABEL[metric],
                        subject=_SUBJECT_LABEL[subject],
                    )
                )
    points.sort(key=lambda point: (point.series, point.scored_at, point.version))
    return points


def score_table_records(progress: TrainingProgress) -> list[dict[str, object]]:
    """One row per stored score, newest first. Independent of the chart toggles."""
    baselines = {model.id: model for model in progress.baselines}
    personals = {model.id: model for model in progress.personals}
    records: list[dict[str, object]] = []
    for score in sorted(progress.scores, key=lambda row: row.scored_at, reverse=True):
        model = _model_for_score(score, baselines, personals)
        if model is None:
            continue
        model_label = (
            f"Baseline {score.version}" if score.user_id is None else f"Mine {score.version}"
        )
        parent = isinstance(model, BaselineModel) and model.is_parent_baseline
        records.append({
            "Scored": score.scored_at,
            "Model": model_label,
            "Status": _STATUS_LABEL.get(model.status, "Candidate"),
            "Parent baseline": "Yes" if parent else "",
            "n": score.n_eval,
            "n agree": score.n_sf_agree,
            "n disagree": score.n_sf_disagree,
            "Top-1": score.val_top1,
            "Top-1 weighted": score.val_top1_weighted,
            "Top-3": score.val_top3,
            "Top-3 weighted": score.val_top3_weighted,
            "Agree top-1": score.val_top1_agree,
            "Agree top-1 weighted": score.val_top1_agree_weighted,
            "Agree top-3": score.val_top3_agree,
            "Agree top-3 weighted": score.val_top3_agree_weighted,
            "Disagree top-1": score.val_top1_disagree,
            "Disagree top-1 weighted": score.val_top1_disagree_weighted,
            "Disagree top-3": score.val_top3_disagree,
            "Disagree top-3 weighted": score.val_top3_disagree_weighted,
            "SF mean": score.sf_delta_mean_pawns,
            "SF mean weighted": score.sf_delta_mean_pawns_weighted,
            "SF median": score.sf_delta_median_pawns,
            "SF median weighted": score.sf_delta_median_pawns_weighted,
        })
    return records


def lineage_layout(progress: TrainingProgress) -> LineageLayout:
    """Newest baseline at the top. Personal chains hang off ``parent_baseline_version``."""
    baseline_nodes = {model.version: _baseline_node(model) for model in progress.baselines}
    grouped: dict[str, list[LineageNode]] = {}
    unattached: list[LineageNode] = []
    for model in progress.personals:
        node = _personal_node(model)
        parent_version = model.parent_baseline_version
        if parent_version and parent_version in baseline_nodes:
            grouped.setdefault(parent_version, []).append(node)
        else:
            unattached.append(node)
    trunk_order = sorted(baseline_nodes.values(), key=lambda node: node.trained_at, reverse=True)
    trunk = tuple(
        TrunkRow(baseline=node, branch=tuple(_order_chain(grouped.get(node.version, []))))
        for node in trunk_order
    )
    return LineageLayout(trunk=trunk, unattached=tuple(_order_chain(unattached)))


def _model_for_score(
    score: TrainingScore,
    baselines: dict[str, BaselineModel],
    personals: dict[str, PersonalModel],
) -> BaselineModel | PersonalModel | None:
    if score.user_id is None:
        return baselines.get(score.model_id)
    return personals.get(score.model_id)


def _elo_points(progress: TrainingProgress, selection: SeriesSelection) -> list[ChartPoint]:
    ratings = rating_by_bot_id(progress)
    points: list[ChartPoint] = []
    if SubjectKind.BASELINE in selection.subjects:
        for baseline in progress.baselines:
            rating = ratings.get(baseline_bot_id(baseline.version))
            if rating is None:
                continue
            points.append(
                _elo_point(rating, baseline.version, baseline.status, SubjectKind.BASELINE)
            )
    if SubjectKind.MINE in selection.subjects:
        for personal in progress.personals:
            rating = ratings.get(personal_bot_id(personal.user_id, personal.version))
            if rating is None:
                continue
            points.append(
                _elo_point(rating, personal.version, personal.status, SubjectKind.MINE)
            )
    return points


def _elo_point(
    rating: StrengthRating,
    version: str,
    status: BaselineModelStatus,
    subject: SubjectKind,
) -> ChartPoint:
    label = series_label(subject, MetricKind.ELO, None, WeightKind.UNWEIGHTED)
    return ChartPoint(
        scored_at=rating.computed_at,
        series=label,
        value=rating.elo,
        axis=ScoreAxis.ELO,
        version=version,
        status=_STATUS_LABEL.get(status, "Candidate"),
        n_eval=rating.games_used,
        metric=_METRIC_LABEL[MetricKind.ELO],
        subject=_SUBJECT_LABEL[subject],
        stderr=rating.stderr,
    )


def _point(
    score: TrainingScore,
    series: str,
    value: float,
    axis: ScoreAxis,
    status: str,
    *,
    metric: str,
    subject: str,
) -> ChartPoint:
    return ChartPoint(
        scored_at=score.scored_at,
        series=series,
        value=value,
        axis=axis,
        version=score.version,
        status=status,
        n_eval=score.n_eval,
        metric=metric,
        subject=subject,
    )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _status_meta(status: BaselineModelStatus, *, parent: bool, origin: str | None) -> str:
    parts = [_STATUS_LABEL.get(status, "Candidate")]
    if parent:
        parts.append("Parent")
    if origin:
        parts.append(origin)
    return " · ".join(parts)


def _baseline_node(model: BaselineModel) -> LineageNode:
    origin = f"from {model.parent_version}" if model.parent_version else None
    return LineageNode(
        title=model.version,
        meta=_status_meta(model.status, parent=model.is_parent_baseline, origin=origin),
        status_key=_STATUS_KEY.get(model.status, "candidate"),
        trained_at=model.trained_at,
        version=model.version,
        parent_version=model.parent_version,
        parent_kind=None,
        is_parent=model.is_parent_baseline,
    )


def _personal_node(model: PersonalModel) -> LineageNode:
    origin: str | None = None
    if model.parent_version and model.parent_kind == _BASELINE_PARENT_KIND:
        origin = f"from baseline {model.parent_version}"
    elif model.parent_version and model.parent_kind == _PERSONAL_PARENT_KIND:
        origin = f"from {model.parent_version}"
    elif model.parent_version:
        origin = f"from {model.parent_version}"
    return LineageNode(
        title=f"You {model.version}",
        meta=_status_meta(model.status, parent=False, origin=origin),
        status_key=_STATUS_KEY.get(model.status, "candidate"),
        trained_at=model.trained_at,
        version=model.version,
        parent_version=model.parent_version,
        parent_kind=model.parent_kind,
        is_parent=False,
    )


def _order_chain(nodes: list[LineageNode]) -> list[LineageNode]:
    """Roots first, then each personal child, oldest sibling first."""
    by_version = {node.version: node for node in nodes}
    children: dict[str, list[LineageNode]] = {node.version: [] for node in nodes}
    roots: list[LineageNode] = []
    for node in nodes:
        parent = node.parent_version
        if node.parent_kind == _PERSONAL_PARENT_KIND and parent in by_version:
            children[parent].append(node)
        else:
            roots.append(node)
    roots.sort(key=lambda node: (node.trained_at, node.version))
    for kids in children.values():
        kids.sort(key=lambda node: (node.trained_at, node.version))
    ordered: list[LineageNode] = []

    def walk(node: LineageNode) -> None:
        ordered.append(node)
        for child in children[node.version]:
            walk(child)

    for root in roots:
        walk(root)
    return ordered
