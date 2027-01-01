"""Hardcoded lane caps. Admission checks one lane and nothing else."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Lane:
    name: str
    ops: frozenset[str]
    cap: int
    when_full: str  # "busy" or "queue"


LANES: tuple[Lane, ...] = (
    Lane("play", frozenset({"load_model", "choose_move", "unload_model"}), 1, "busy"),
    Lane("train", frozenset({"fit", "score", "score_weights"}), 1, "queue"),
    Lane("strength", frozenset({"strength_match"}), 1, "queue"),
    Lane("evaluate", frozenset({"evaluate_positions"}), 1, "queue"),
    # Bulk evaluation for the dump job, so user pipelines never queue behind it.
    Lane("evaluate_bulk", frozenset({"evaluate_positions"}), 1, "queue"),
)

QUEUE_LANES: tuple[str, ...] = tuple(lane.name for lane in LANES if lane.when_full == "queue")

_BY_OP = {op: lane for lane in reversed(LANES) for op in lane.ops}
_BULK_EVAL = next(lane for lane in LANES if lane.name == "evaluate_bulk")


def lane_for(op: str, *, bulk: bool = False) -> Lane:
    if bulk and op in _BULK_EVAL.ops:
        return _BULK_EVAL
    try:
        return _BY_OP[op]
    except KeyError as exc:
        raise KeyError(f"unknown engine op {op!r}") from exc


def admit(op: str, *, running: int) -> str:
    """Return ``start`` or ``queue``. Raise ``Busy`` via the caller when the lane says so.

    ``running`` is how many of this lane are already in progress, not queued.
    A queued job is not running. Play's cap counts a loaded model.
    """
    lane = lane_for(op)
    if running < lane.cap:
        return "start"
    if lane.when_full == "busy":
        return "busy"
    return "queue"
