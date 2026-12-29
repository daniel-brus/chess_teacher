"""Chart lines, score table, and lineage for the training page."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from chess_teacher.pipelines.neural_network.data.models import (
    BaselineModel,
    BaselineModelStatus,
    PersonalModel,
    StrengthRating,
    TrainingState,
)
from chess_teacher.pipelines.neural_network.model.candidate_eval import (
    MAX_CANDIDATES,
    MOVE_FEAT_DIM,
)
from chess_teacher.pipelines.neural_network.training.eval_metrics import EvalMetrics
from chess_teacher.pipelines.neural_network.training.training_progress import (
    LineageLayout,
    LineageNode,
    MetricKind,
    SeriesSelection,
    SliceKind,
    SubjectKind,
    TrainingProgress,
    TrunkRow,
    WeightKind,
    arena_table_records,
    chart_points,
    lineage_layout,
    load_training_progress,
    score_table_records,
    series_label,
)
from chess_teacher.pipelines.neural_network.training.training_scores import (
    TrainingScore,
    training_score_from_eval,
)
from streamlit_utils.training_chart import build_score_chart
from streamlit_utils.training_lineage import (
    _CANVAS_W,
    _DEFAULT_MAX_EVENTS,
    _layout_boxes,
    _place_chronological,
    _render_png,
    lineage_edges,
)


def _when(hour: int) -> datetime:
    return datetime(2026, 10, 1, hour, tzinfo=UTC)


def _style_metrics() -> str:
    return json.dumps({
        "head_candidate_style": 1.0,
        "move_feat_dim": MOVE_FEAT_DIM,
        "max_candidates": MAX_CANDIDATES,
    })


def _metrics(*, disagree: float | None) -> EvalMetrics:
    return EvalMetrics(
        top1_overall=0.40,
        top3_overall=0.70,
        top1_sf_agree=0.80,
        top3_sf_agree=0.90,
        top1_sf_disagree=disagree,
        top3_sf_disagree=None if disagree is None else disagree + 0.1,
        top1_overall_weighted=0.38,
        n_eval=20,
        n_dropped=0,
        n_sf_agree=8,
        n_sf_disagree=12,
        sf_disagree_frac=0.6,
        sf_delta_mean_pawns=-0.25,
        sf_delta_median_pawns=-0.10,
        top3_overall_weighted=0.66,
        top1_sf_agree_weighted=0.77,
        top3_sf_agree_weighted=0.88,
        top1_sf_disagree_weighted=None if disagree is None else 0.18,
        top3_sf_disagree_weighted=None if disagree is None else 0.28,
    )


def _baseline(
    version: str,
    *,
    hour: int,
    status: BaselineModelStatus,
    parent: bool = False,
    parent_version: str | None = None,
) -> BaselineModel:
    return BaselineModel(
        id=f"base-{version}",
        version=version,
        trained_at=_when(hour),
        model_uri=f"s3://models/{version}",
        status=status,
        is_parent_baseline=parent,
        parent_version=parent_version,
        eval_metrics=_style_metrics(),
    )


def _personal(
    version: str,
    *,
    hour: int,
    status: BaselineModelStatus,
    parent_version: str | None,
    parent_kind: str | None,
    parent_baseline_version: str | None,
    user_id: str = "user-1",
) -> PersonalModel:
    return PersonalModel(
        id=f"me-{version}",
        user_id=user_id,
        version=version,
        trained_at=_when(hour),
        model_uri=f"s3://models/me-{version}",
        status=status,
        parent_version=parent_version,
        parent_kind=parent_kind,
        parent_baseline_version=parent_baseline_version,
        eval_metrics=_style_metrics(),
    )


def _score(
    *,
    model_id: str,
    version: str,
    user_id: str | None,
    hour: int,
    disagree: float | None = 0.2,
) -> TrainingScore:
    pipeline = "baseline_training" if user_id is None else "personal_training"
    return training_score_from_eval(
        run_id=f"run-{model_id}",
        pipeline_name=pipeline,
        user_id=user_id,
        version=version,
        model_id=model_id,
        scored_at=_when(hour),
        metrics=_metrics(disagree=disagree),
    )


def _progress() -> TrainingProgress:
    older = _baseline("v1", hour=1, status=BaselineModelStatus.ARCHIVED)
    current = _baseline(
        "v2",
        hour=3,
        status=BaselineModelStatus.PRODUCTION,
        parent=True,
        parent_version="v1",
    )
    first = _personal(
        "v1",
        hour=4,
        status=BaselineModelStatus.ARCHIVED,
        parent_version="v2",
        parent_kind="baseline",
        parent_baseline_version="v2",
    )
    second = _personal(
        "v2",
        hour=5,
        status=BaselineModelStatus.PRODUCTION,
        parent_version="v1",
        parent_kind="personal",
        parent_baseline_version="v2",
    )
    loose = _personal(
        "v9",
        hour=2,
        status=BaselineModelStatus.CANDIDATE,
        parent_version=None,
        parent_kind=None,
        parent_baseline_version=None,
    )
    return TrainingProgress(
        baselines=(current, older),
        personals=(second, first, loose),
        scores=(
            _score(model_id=older.id, version="v1", user_id=None, hour=1, disagree=None),
            _score(model_id=current.id, version="v2", user_id=None, hour=3),
            _score(model_id=first.id, version="v1", user_id="user-1", hour=4),
            _score(model_id=second.id, version="v2", user_id="user-1", hour=5),
        ),
    )


def test_default_lines_are_elo_and_mean_gap_without_agree_slices() -> None:
    progress = replace(
        _progress(),
        ratings=(
            _rating("baseline:v2", elo=1810, hour=8),
            _rating("personal:user-1:v2", elo=1600, hour=5),
        ),
    )
    points = chart_points(progress, SeriesSelection.default())
    series = {point.series for point in points}
    assert series == {
        series_label(SubjectKind.BASELINE, MetricKind.ELO, None, WeightKind.UNWEIGHTED),
        series_label(SubjectKind.MINE, MetricKind.ELO, None, WeightKind.UNWEIGHTED),
        series_label(SubjectKind.BASELINE, MetricKind.SF_MEAN, None, WeightKind.UNWEIGHTED),
        series_label(SubjectKind.MINE, MetricKind.SF_MEAN, None, WeightKind.UNWEIGHTED),
    }
    elo = next(point for point in points if point.metric == "Elo" and point.version == "v2" and point.subject == "Baseline")
    assert elo.value == 1810
    assert elo.stderr == 40
    assert {point.axis.value for point in points} == {"elo", "pawns"}


def test_weighted_and_top3_can_be_on_with_the_defaults() -> None:
    selection = SeriesSelection(
        subjects=frozenset({SubjectKind.BASELINE}),
        metrics=frozenset({MetricKind.TOP1, MetricKind.TOP3, MetricKind.SF_MEDIAN}),
        slices=frozenset({SliceKind.AGREE}),
        weights=frozenset({WeightKind.WEIGHTED}),
    )
    series = {point.series for point in chart_points(_progress(), selection)}
    assert series == {
        "Baseline · Top-1 · agree · weighted",
        "Baseline · Top-3 · agree · weighted",
        "Baseline · SF median gap · weighted",
    }


def test_score_table_is_newest_first_and_marks_the_parent() -> None:
    records = score_table_records(_progress())
    assert [row["Model"] for row in records] == ["Mine v2", "Mine v1", "Baseline v2", "Baseline v1"]
    assert records[2]["Parent baseline"] == "Yes"
    assert records[2]["Status"] == "Promoted"
    assert records[3]["Disagree top-1"] is None


def test_lineage_puts_the_personal_chain_beside_its_baseline() -> None:
    layout = lineage_layout(_progress())
    assert [row.baseline.version for row in layout.trunk] == ["v2", "v1"]
    assert [node.version for node in layout.trunk[0].branch] == ["v1", "v2"]
    assert "Parent" in layout.trunk[0].baseline.meta
    assert layout.trunk[0].baseline.is_parent is True
    assert layout.trunk[0].branch[0].title == "You v1"
    assert layout.trunk[0].branch[0].meta == "Replaced · from baseline v2"
    assert layout.trunk[0].branch[1].meta == "Promoted · from v1"
    assert [node.version for node in layout.unattached] == ["v9"]
    edges = lineage_edges(layout)
    baseline_solid = {
        (edge.source, edge.target)
        for edge in edges
        if edge.style == "solid" and edge.source_kind == "baseline"
    }
    personal_solid = {
        (edge.source, edge.target)
        for edge in edges
        if edge.style == "solid" and edge.source_kind == "personal"
    }
    dotted = {(edge.source, edge.target) for edge in edges if edge.style == "dotted"}
    assert baseline_solid == {("v1", "v2")}
    assert personal_solid == {("v1", "v2")}
    # Only the arm root gets the dotted baseline link.
    assert dotted == {("v2", "v1")}


def _dual_track_layout() -> LineageLayout:
    """Two baseline→personal forks plus one personal child (weight parentage)."""
    t0 = datetime(2026, 11, 10, 12, 0, tzinfo=UTC)

    def at(hours: int) -> datetime:
        return t0 + timedelta(hours=hours)

    def baseline(
        version: str,
        hours: int,
        *,
        status: str,
        parent: bool,
        parent_version: str | None,
    ) -> LineageNode:
        return LineageNode(
            title=version,
            meta="",
            status_key=status,
            trained_at=at(hours),
            version=version,
            parent_version=parent_version,
            parent_kind=None,
            is_parent=parent,
        )

    def personal(
        version: str,
        hours: int,
        *,
        status: str,
        parent_version: str | None,
        parent_kind: str | None,
    ) -> LineageNode:
        return LineageNode(
            title=f"You {version}",
            meta="",
            status_key=status,
            trained_at=at(hours),
            version=version,
            parent_version=parent_version,
            parent_kind=parent_kind,
            is_parent=False,
        )

    return LineageLayout(
        trunk=(
            TrunkRow(
                baseline=baseline(
                    "v122", 60, status="promoted", parent=True, parent_version="v121"
                ),
                branch=(
                    personal(
                        "v3",
                        72,
                        status="promoted",
                        parent_version="v2",
                        parent_kind="personal",
                    ),
                    personal(
                        "v2",
                        66,
                        status="replaced",
                        parent_version="v122",
                        parent_kind="baseline",
                    ),
                ),
            ),
            TrunkRow(
                baseline=baseline(
                    "v121", 36, status="replaced", parent=False, parent_version="v120"
                ),
                branch=(
                    personal(
                        "v1",
                        42,
                        status="replaced",
                        parent_version="v121",
                        parent_kind="baseline",
                    ),
                ),
            ),
            TrunkRow(
                baseline=baseline("v120", 0, status="replaced", parent=False, parent_version=None),
                branch=(),
            ),
        ),
        unattached=(),
    )


def test_lineage_dual_track_weight_parentage_edges() -> None:
    edges = lineage_edges(_dual_track_layout())
    dotted = {(edge.source, edge.target) for edge in edges if edge.style == "dotted"}
    personal_solid = {
        (edge.source, edge.target)
        for edge in edges
        if edge.style == "solid" and edge.source_kind == "personal"
    }
    assert dotted == {("v121", "v1"), ("v122", "v2")}
    assert personal_solid == {("v2", "v3")}
    assert ("v1", "v2") not in personal_solid


def test_lineage_layout_is_two_tracks_with_shared_fork_rows() -> None:
    placed, _total = _place_chronological(_dual_track_layout(), max_events=_DEFAULT_MAX_EVENTS)
    boxes = _layout_boxes(placed)
    xs = {round(box.x, 1) for box in boxes.values()}
    assert len(xs) == 2
    # Direct baseline→personal forks share a row.
    assert boxes["baseline:v121"].y == boxes["personal:v1"].y
    assert boxes["baseline:v122"].y == boxes["personal:v2"].y
    # Newer fork above older fork.
    assert boxes["baseline:v122"].y < boxes["baseline:v121"].y
    # Personal child stays on the Yours track (same x as its arm root).
    assert boxes["personal:v3"].x == boxes["personal:v2"].x


def test_dual_axis_chart_keeps_elo_and_pawns_independent() -> None:
    progress = replace(
        _progress(),
        ratings=(_rating("baseline:v2", elo=1810, hour=8),),
    )
    chart = build_score_chart(chart_points(progress, SeriesSelection.default()))
    assert chart is not None
    spec = chart.to_dict()
    assert spec["resolve"]["scale"]["y"] == "independent"
    encodings = [layer["encoding"] for layer in spec["layer"] if "encoding" in layer]
    assert any(encoding.get("strokeDash", {}).get("field") == "subject" for encoding in encodings)
    assert any(encoding.get("shape", {}).get("field") == "marker" for encoding in encodings)
    assert any(encoding.get("color", {}).get("field") == "metric" for encoding in encodings)


def test_accuracy_only_chart_uses_one_axis() -> None:
    selection = SeriesSelection(
        subjects=frozenset({SubjectKind.MINE}),
        metrics=frozenset({MetricKind.TOP3}),
        slices=frozenset({SliceKind.OVERALL}),
        weights=frozenset({WeightKind.UNWEIGHTED}),
    )
    chart = build_score_chart(chart_points(_progress(), selection))
    assert chart is not None
    spec = chart.to_dict()
    assert "layer" not in spec
    assert spec["encoding"]["y"]["title"] == "Accuracy"
    assert spec["encoding"]["shape"]["field"] == "marker"
    assert spec["mark"]["point"]["filled"] is True


def test_load_keeps_only_this_user_and_known_models(monkeypatch) -> None:
    progress = _progress()
    other = _score(model_id="someone-else", version="v1", user_id="user-2", hour=6)
    orphan = _score(model_id="missing", version="v8", user_id=None, hour=6)
    monkeypatch.setattr(
        BaselineModel,
        "fetch_all_ordered",
        lambda _db: list(progress.baselines),
    )
    monkeypatch.setattr(
        PersonalModel,
        "rows_for_user",
        lambda _db, user_id: list(progress.personals) if user_id == "user-1" else [],
    )
    monkeypatch.setattr(
        TrainingScore,
        "fetch_all_from_db",
        lambda _db, **_kwargs: [*progress.scores, other, orphan],
    )
    monkeypatch.setattr(
        TrainingState,
        "for_baseline",
        lambda _db: TrainingState(scope="baseline"),
    )
    monkeypatch.setattr(
        StrengthRating,
        "fetch_all_from_db",
        lambda _db, **_kwargs: [],
    )
    loaded = load_training_progress(MagicMock(), "user-1")
    assert {score.model_id for score in loaded.scores} == {
        score.model_id for score in progress.scores
    }
    assert len(loaded.personals) == 3
    assert loaded.model_tree_started_at is None


def test_load_hides_models_before_nuclear_cutoff(monkeypatch) -> None:
    progress = _progress()
    cutoff = _when(3)
    monkeypatch.setattr(
        BaselineModel,
        "fetch_all_ordered",
        lambda _db: list(progress.baselines),
    )
    monkeypatch.setattr(
        PersonalModel,
        "rows_for_user",
        lambda _db, user_id: list(progress.personals),
    )
    monkeypatch.setattr(
        TrainingScore,
        "fetch_all_from_db",
        lambda _db, **_kwargs: list(progress.scores),
    )
    monkeypatch.setattr(
        TrainingState,
        "for_baseline",
        lambda _db: TrainingState(scope="baseline", model_tree_started_at=cutoff),
    )
    monkeypatch.setattr(
        StrengthRating,
        "fetch_all_from_db",
        lambda _db, **_kwargs: [],
    )
    loaded = load_training_progress(MagicMock(), "user-1")
    assert {model.version for model in loaded.baselines} == {"v2"}
    assert {model.version for model in loaded.personals} == {"v1", "v2"}
    assert {score.model_id for score in loaded.scores} == {"base-v2", "me-v1", "me-v2"}
    assert loaded.model_tree_started_at == cutoff


def _rating(bot_id: str, *, elo: float, hour: int) -> StrengthRating:
    return StrengthRating(
        id=f"{bot_id}-{hour}",
        bot_id=bot_id,
        anchor_set_id="stockfish:elo:1500",
        elo=elo,
        stderr=40.0,
        games_used=100,
        computed_at=_when(hour),
    )


def test_load_keeps_newest_rating_for_visible_models(monkeypatch) -> None:
    progress = _progress()
    monkeypatch.setattr(BaselineModel, "fetch_all_ordered", lambda _db: list(progress.baselines))
    monkeypatch.setattr(
        PersonalModel,
        "rows_for_user",
        lambda _db, user_id: list(progress.personals),
    )
    monkeypatch.setattr(
        TrainingScore,
        "fetch_all_from_db",
        lambda _db, **_kwargs: list(progress.scores),
    )
    monkeypatch.setattr(
        TrainingState,
        "for_baseline",
        lambda _db: TrainingState(scope="baseline"),
    )
    monkeypatch.setattr(
        StrengthRating,
        "fetch_all_from_db",
        lambda _db, **_kwargs: [
            _rating("baseline:v2", elo=1700, hour=4),
            _rating("baseline:v2", elo=1810, hour=8),
            _rating("personal:user-1:v2", elo=1600, hour=5),
            _rating("personal:user-2:v2", elo=2100, hour=6),
            _rating("baseline:v9", elo=1500, hour=7),
        ],
    )
    loaded = load_training_progress(MagicMock(), "user-1")
    by_bot = {rating.bot_id: rating.elo for rating in loaded.ratings}
    assert by_bot == {"baseline:v2": 1810, "personal:user-1:v2": 1600}
    rows = {row["Model"]: row["Elo"] for row in arena_table_records(loaded, "user-1")}
    assert rows["Baseline v2"] == "1810"
    assert rows["Mine v2"] == "1600"
    assert rows["Baseline v1"] == ""


def test_lineage_png_keeps_width_and_grows_with_the_tree() -> None:
    small, _total = _place_chronological(
        lineage_layout(_progress()), max_events=_DEFAULT_MAX_EVENTS
    )
    large, _total = _place_chronological(_dual_track_layout(), max_events=_DEFAULT_MAX_EVENTS)
    small_png = _render_png(small)
    large_png = _render_png(large)
    assert small_png.size[0] == _CANVAS_W
    assert large_png.size[0] == _CANVAS_W
    assert large_png.size[1] > small_png.size[1]
