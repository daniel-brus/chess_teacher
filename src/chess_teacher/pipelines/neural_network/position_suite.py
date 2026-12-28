"""Fixed position suite for rating-band baselines.

Bounds are provisional until they are measured on held-out human games.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess

from chess_teacher.pipelines.neural_network.rating_bands import RatingBucket

DEFAULT_SUITE_PATH = Path(__file__).with_name("position_suite_positions.json")

# Provisional. Lower bands may miss more tactics than higher bands.
PROVISIONAL_BOUNDS: dict[str, dict[str, float]] = {
    RatingBucket.UNDER_700.value: {"max_blunder_rate": 0.85, "min_best_rate": 0.05},
    RatingBucket.RATING_700_1000.value: {"max_blunder_rate": 0.75, "min_best_rate": 0.10},
    RatingBucket.RATING_1000_1300.value: {"max_blunder_rate": 0.65, "min_best_rate": 0.15},
    RatingBucket.RATING_1300_1600.value: {"max_blunder_rate": 0.55, "min_best_rate": 0.20},
    RatingBucket.RATING_1600_1900.value: {"max_blunder_rate": 0.45, "min_best_rate": 0.30},
    RatingBucket.RATING_1900_2200.value: {"max_blunder_rate": 0.35, "min_best_rate": 0.40},
    RatingBucket.OVER_2200.value: {"max_blunder_rate": 0.25, "min_best_rate": 0.50},
}

Chooser = Callable[[chess.Board], str]


@dataclass(frozen=True)
class SuitePosition:
    id: str
    fen: str
    kind: str
    forbidden_uci: tuple[str, ...] = ()
    accepted_uci: tuple[str, ...] = ()


def load_suite(path: Path | None = None) -> list[SuitePosition]:
    raw = json.loads((path or DEFAULT_SUITE_PATH).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("position suite must be a list")
    positions: list[SuitePosition] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("position suite entries must be objects")
        fen = str(item["fen"])
        chess.Board(fen)
        kind = str(item["kind"])
        if kind not in {"blunder", "best"}:
            raise ValueError(f"unknown suite kind {kind!r}")
        positions.append(
            SuitePosition(
                id=str(item["id"]),
                fen=fen,
                kind=kind,
                forbidden_uci=tuple(str(move) for move in item.get("forbidden_uci") or ()),
                accepted_uci=tuple(str(move) for move in item.get("accepted_uci") or ()),
            )
        )
    return positions


def evaluate_suite(
    chooser: Chooser,
    *,
    bucket: RatingBucket | str,
    positions: Sequence[SuitePosition] | None = None,
) -> dict[str, Any]:
    """Score a chooser. Blunder positions fail on a forbidden move."""
    rows = list(positions) if positions is not None else load_suite()
    blunder_total = 0
    blunder_hits = 0
    best_total = 0
    best_hits = 0
    details: list[dict[str, Any]] = []
    for position in rows:
        board = chess.Board(position.fen)
        chosen = chooser(board)
        if position.kind == "blunder":
            blunder_total += 1
            hit = chosen in position.forbidden_uci
            blunder_hits += int(hit)
        else:
            best_total += 1
            hit = chosen in position.accepted_uci
            best_hits += int(hit)
        details.append({"id": position.id, "kind": position.kind, "chosen": chosen, "hit": hit})
    blunder_rate = (blunder_hits / blunder_total) if blunder_total else 0.0
    best_rate = (best_hits / best_total) if best_total else 0.0
    bounds = PROVISIONAL_BOUNDS[str(bucket)]
    passed = blunder_rate <= bounds["max_blunder_rate"] and best_rate >= bounds["min_best_rate"]
    return {
        "bucket": str(bucket),
        "positions": len(rows),
        "blunder_total": blunder_total,
        "blunder_hits": blunder_hits,
        "blunder_rate": blunder_rate,
        "best_total": best_total,
        "best_hits": best_hits,
        "best_rate": best_rate,
        "bounds": bounds,
        "bounds_provisional": True,
        "passed": passed,
        "details": details,
    }
