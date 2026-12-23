"""Altair chart for training scores.

Color marks the metric. Baseline lines are dashed and personal lines are solid.
The left axis uses square markers. The right axis uses circles and a lighter axis.
"""

from __future__ import annotations

from collections.abc import Sequence

import altair as alt
import polars as pl

from chess_teacher.pipelines.neural_network.training_progress import (
    METRIC_OPTIONS,
    ChartPoint,
    ScoreAxis,
)

_CHART_HEIGHT = 420
_METRIC_COLORS = {
    "Elo": "#1d4ed8",
    "Top-1": "#0f766e",
    "Top-3": "#7c3aed",
    "SF mean gap": "#c2410c",
    "SF median gap": "#a16207",
}
_SUBJECT_DASH = {
    "Baseline": [7, 4],
    "Mine": [1, 0],
}
def build_score_chart(points: Sequence[ChartPoint]) -> alt.Chart | alt.LayerChart | None:
    """Draw the selected lines. Elo stays on the left when it is present."""
    if not points:
        return None
    left_axis, right_axis = _axis_sides(points)
    left = [point for point in points if point.axis is left_axis]
    right = [point for point in points if right_axis is not None and point.axis is right_axis]
    drawn = {point.metric for point in points}
    left_title = _axis_title(left_axis)
    right_title = None if right_axis is None else _axis_title(right_axis)
    axis_domain = [left_title] if right_title is None else [left_title, right_title]
    layers: list[alt.Chart] = []
    if left:
        layers.extend(
            _axis_layers(
                left,
                side="left",
                title=left_title,
                zero=left_axis is ScoreAxis.PAWNS,
                drawn=drawn,
                axis_domain=axis_domain,
            )
        )
    if right and right_title is not None:
        layers.extend(
            _axis_layers(
                right,
                side="right",
                title=right_title,
                zero=right_axis is ScoreAxis.PAWNS,
                drawn=drawn,
                axis_domain=axis_domain,
            )
        )
    if not layers:
        return None
    if len(layers) == 1:
        return layers[0].properties(height=_CHART_HEIGHT)
    chart = alt.layer(*layers).properties(height=_CHART_HEIGHT)
    if right:
        return chart.resolve_scale(y="independent", color="shared", shape="shared")
    return chart


def accuracy_needs_own_chart(points: Sequence[ChartPoint]) -> bool:
    """Accuracy cannot share the Elo axis or the pawn-gap axis."""
    axes = {point.axis for point in points}
    return ScoreAxis.ELO in axes and ScoreAxis.ACCURACY in axes and ScoreAxis.PAWNS in axes


def build_accuracy_chart(points: Sequence[ChartPoint]) -> alt.Chart | alt.LayerChart | None:
    accuracy = [point for point in points if point.axis is ScoreAxis.ACCURACY]
    if not accuracy:
        return None
    layers = _axis_layers(
        accuracy,
        side="left",
        title="Accuracy",
        zero=False,
        drawn={point.metric for point in accuracy},
        axis_domain=["Accuracy"],
    )
    if len(layers) == 1:
        return layers[0].properties(height=280)
    return alt.layer(*layers).properties(height=280)


def _axis_sides(points: Sequence[ChartPoint]) -> tuple[ScoreAxis, ScoreAxis | None]:
    axes = {point.axis for point in points}
    if ScoreAxis.ELO in axes:
        if ScoreAxis.PAWNS in axes:
            return ScoreAxis.ELO, ScoreAxis.PAWNS
        if ScoreAxis.ACCURACY in axes:
            return ScoreAxis.ELO, ScoreAxis.ACCURACY
        return ScoreAxis.ELO, None
    if ScoreAxis.ACCURACY in axes and ScoreAxis.PAWNS in axes:
        return ScoreAxis.ACCURACY, ScoreAxis.PAWNS
    if ScoreAxis.ACCURACY in axes:
        return ScoreAxis.ACCURACY, None
    return ScoreAxis.PAWNS, None


def _axis_title(axis: ScoreAxis) -> str:
    if axis is ScoreAxis.ELO:
        return "Elo"
    if axis is ScoreAxis.PAWNS:
        return "Pawns vs Stockfish"
    return "Accuracy"


def _axis_layers(
    points: Sequence[ChartPoint],
    *,
    side: str,
    title: str,
    zero: bool,
    drawn: set[str],
    axis_domain: list[str],
) -> list[alt.Chart]:
    frame = _frame(points, marker=title)
    opacity = 1.0 if side == "left" else 0.45
    y = alt.Y(
        "value:Q",
        title=title,
        scale=alt.Scale(zero=zero),
        axis=alt.Axis(
            orient=side,
            labelOpacity=opacity,
            titleOpacity=opacity,
            tickOpacity=opacity,
            domainOpacity=opacity,
        ),
    )
    metric_domain = [label for _kind, label in METRIC_OPTIONS if label in drawn]
    color = alt.Color(
        "metric:N",
        title="Metric",
        scale=alt.Scale(
            domain=metric_domain,
            range=[_METRIC_COLORS[label] for label in metric_domain],
        ),
        legend=alt.Legend(orient="bottom", columns=3),
    )
    dash = alt.StrokeDash(
        "subject:N",
        title="Model",
        scale=alt.Scale(
            domain=["Baseline", "Mine"],
            range=[_SUBJECT_DASH["Baseline"], _SUBJECT_DASH["Mine"]],
        ),
        legend=alt.Legend(orient="bottom"),
    )
    shape = alt.Shape(
        "marker:N",
        title="Axis",
        scale=alt.Scale(
            domain=axis_domain,
            range=["square", "circle"][: len(axis_domain)],
        ),
        legend=alt.Legend(orient="bottom"),
    )
    line = (
        alt.Chart(frame)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=60))
        .encode(
            x=alt.X("scored_at:T", title="When"),
            y=y,
            color=color,
            strokeDash=dash,
            shape=shape,
            detail="series:N",
            tooltip=[
                alt.Tooltip("series:N", title="Line"),
                alt.Tooltip("version:N", title="Version"),
                alt.Tooltip("status:N", title="Status"),
                alt.Tooltip("n_eval:Q", title="Games or eval rows", format=","),
                alt.Tooltip("value:Q", title="Value", format=".1f"),
                alt.Tooltip("stderr:Q", title="Standard error", format=".1f"),
                alt.Tooltip("scored_at:T", title="When"),
            ],
        )
    )
    layers = [line]
    band = frame.filter(pl.col("stderr").is_not_null())
    if band.height > 0:
        layers.append(
            alt.Chart(band)
            .mark_rule(opacity=0.7)
            .encode(
                x=alt.X("scored_at:T"),
                y=alt.Y("low:Q", axis=None, scale=alt.Scale(zero=zero), title=title),
                y2="high:Q",
                color=color,
                detail="series:N",
            )
        )
    return layers


def _frame(points: Sequence[ChartPoint], *, marker: str) -> pl.DataFrame:
    return pl.DataFrame({
        "scored_at": [point.scored_at for point in points],
        "series": [point.series for point in points],
        "metric": [point.metric for point in points],
        "subject": [point.subject for point in points],
        "marker": [marker for _point in points],
        "value": [point.value for point in points],
        "stderr": [point.stderr for point in points],
        "low": [
            None if point.stderr is None else point.value - point.stderr for point in points
        ],
        "high": [
            None if point.stderr is None else point.value + point.stderr for point in points
        ],
        "version": [point.version for point in points],
        "status": [point.status for point in points],
        "n_eval": [point.n_eval for point in points],
    })
