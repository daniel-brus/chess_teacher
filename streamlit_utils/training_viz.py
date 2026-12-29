"""Training-page body helpers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import streamlit as st

from chess_teacher.pipelines.neural_network.data.models import (
    BaselineModel,
    BaselineModelStatus,
    PersonalModel,
    StrengthRating,
)
from chess_teacher.pipelines.neural_network.training.training_progress import (
    ScoreAxis,
    SeriesSelection,
    TrainingProgress,
    arena_table_records,
    baseline_bot_id,
    chart_points,
    format_arena_rating,
    lineage_layout,
    personal_bot_id,
    rating_by_bot_id,
    score_table_records,
)
from streamlit_utils.training_chart import (
    accuracy_needs_own_chart,
    build_accuracy_chart,
    build_score_chart,
)
from streamlit_utils.training_lineage import render_lineage


def render_training_body(
    progress: TrainingProgress,
    *,
    user_id: str,
    selection_widgets: Callable[[], SeriesSelection],
) -> None:
    """Arena ratings, score chart, lineage diagram, then score table."""
    layout = lineage_layout(progress)
    ratings = rating_by_bot_id(progress)

    st.subheader("Arena")
    st.caption(
        "Each model plays Stockfish, starting at 1500. A clean sweep moves the "
        "opponent by 400. The rating is fitted from those games. The ± is the "
        "standard error."
    )
    baseline = _production(progress.baselines)
    personal = _production(progress.personals)
    left, right = st.columns(2)
    left.metric(
        "Baseline",
        _metric_value(
            None if baseline is None else ratings.get(baseline_bot_id(baseline.version))
        ),
        help=None if baseline is None else f"Production {baseline.version}",
    )
    right.metric(
        "Yours",
        _metric_value(
            None
            if personal is None
            else ratings.get(personal_bot_id(user_id, personal.version))
        ),
        help=None if personal is None else f"Production {personal.version}",
    )
    arena_rows = arena_table_records(progress, user_id)
    if arena_rows:
        _arena_table(arena_rows[:8])
        if len(arena_rows) > 8:
            with st.expander(f"All arena ratings ({len(arena_rows)} models)"):
                _arena_table(arena_rows)

    st.subheader("Scores")
    selection = selection_widgets()
    points = chart_points(progress, selection)
    split_accuracy = accuracy_needs_own_chart(points)
    chart_points_for_main = (
        [point for point in points if point.axis is not ScoreAxis.ACCURACY]
        if split_accuracy
        else points
    )
    chart = build_score_chart(chart_points_for_main)
    if chart is None:
        st.info("No scores for the selected lines.")
    else:
        st.caption(
            "Dashed lines are the baseline. Solid lines are yours. "
            "Each metric has its own color. Squares mark the left axis. "
            "Circles mark the right axis, which is drawn lighter. "
            "Elo bars show the standard error."
        )
        st.altair_chart(chart, width="stretch")
        _model_line_legend()
        if split_accuracy:
            st.caption(
                "Accuracy is on its own chart. Elo and the pawn gap already use both axes."
            )
            accuracy_chart = build_accuracy_chart(points)
            if accuracy_chart is not None:
                st.altair_chart(accuracy_chart, width="stretch")
                _model_line_legend()

    st.subheader("Lineage")
    st.caption(
        "Two tracks (Baseline | Yours), newest toward the top. "
        "Dotted horizontal = personal trained directly on that baseline. "
        "Solid arrows = weight parent → child."
    )
    if not progress.personals:
        st.caption("You do not have a personal model yet.")
    render_lineage(layout, ratings=ratings, user_id=user_id)

    records = score_table_records(progress)
    with st.expander(f"Score table ({len(records)} rows)", expanded=False):
        if not records:
            st.info("No validation scores stored yet.")
        else:
            st.caption(
                "Every stored score for the baseline and your models. "
                "The toggles above apply to the graph."
            )
            number = st.column_config.NumberColumn
            column_config: dict[str, object] = {
                "Scored": st.column_config.DatetimeColumn("Scored"),
                "n": number("n", format="%d"),
                "n agree": number("n agree", format="%d"),
                "n disagree": number("n disagree", format="%d"),
            }
            count_columns = {
                "Scored",
                "Model",
                "Status",
                "Parent baseline",
                "n",
                "n agree",
                "n disagree",
            }
            for column in records[0]:
                if column not in count_columns:
                    column_config[column] = number(column, format="%.3f")
            st.dataframe(records, hide_index=True, width="stretch", column_config=column_config)


def _model_line_legend() -> None:
    st.html(
        "<div style='display:flex;gap:18px;align-items:center;justify-content:center;"
        "margin:-8px 0 8px 0;font-size:0.85rem;color:#475569;'>"
        "<span>Model</span>"
        "<span style='display:inline-flex;align-items:center;gap:6px;'>"
        "<span style='width:28px;border-top:2px dashed #334155;'></span>Baseline</span>"
        "<span style='display:inline-flex;align-items:center;gap:6px;'>"
        "<span style='width:28px;border-top:2px solid #334155;'></span>Mine</span>"
        "</div>"
    )


def _arena_table(rows: list[dict[str, object]]) -> None:
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Trained": st.column_config.DatetimeColumn("Trained"),
        },
    )


def _production(
    models: tuple[BaselineModel, ...] | tuple[PersonalModel, ...],
) -> BaselineModel | PersonalModel | None:
    for model in models:
        if model.status is BaselineModelStatus.PRODUCTION:
            return model
    return None


def _metric_value(rating: StrengthRating | None) -> str:
    return format_arena_rating(rating) or "Not scored yet"


def format_cutoff_caption(started_at: datetime | None) -> str | None:
    if started_at is None:
        return None
    return (
        f"Lineage cutoff active since {started_at.isoformat(sep=' ', timespec='minutes')} "
        "(models trained before a nuclear reset are hidden)."
    )
