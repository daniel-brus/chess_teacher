"""Fixed position suite for rating-band baseline and personal-model checks.

Scores a chooser on two kinds of positions:

- ``blunder``: fail if the chosen move is in the forbidden UCI list
- ``best``: succeed if the chosen move is in the accepted UCI list

The suite runner takes a callback ``(board) -> uci move`` so callers can plug
in live play, a stored model, or a fake chooser in tests. This module does
not load TensorFlow, Stockfish, or change training, serving, or promotion.

Rating-band numeric bounds in this file are **provisional**. The training
scheme requires setting them from held-out games of real players in each
Chess.com bucket, not from engine-perfect play.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess

from chess_teacher.utils.logging import get_logger

KIND_BLUNDER = "blunder"
KIND_BEST = "best"
SUITE_KINDS = frozenset({KIND_BLUNDER, KIND_BEST})

# Chess.com buckets from the rating-band training scheme.
# Lower bound inclusive, upper bound exclusive, except over_2200 (2200+).
BUCKET_UNDER_700 = "under_700"
BUCKET_700_1000 = "700_1000"
BUCKET_1000_1300 = "1000_1300"
BUCKET_1300_1600 = "1300_1600"
BUCKET_1600_1900 = "1600_1900"
BUCKET_1900_2200 = "1900_2200"
BUCKET_OVER_2200 = "over_2200"

RATING_BUCKET_IDS: tuple[str, ...] = (
    BUCKET_UNDER_700,
    BUCKET_700_1000,
    BUCKET_1000_1300,
    BUCKET_1300_1600,
    BUCKET_1600_1900,
    BUCKET_1900_2200,
    BUCKET_OVER_2200,
)

# Product target from the scheme: about 100 fixed positions.
SUITE_TARGET_SIZE = 100

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent / "position_suite_starter.json"
SUITE_PROGRESS_EVERY = 10

Chooser = Callable[[chess.Board], str | chess.Move]
logger = get_logger()


@dataclass(frozen=True)
class SuiteBounds:
    """Pass thresholds for one rating bucket.

    ``max_blunder_rate`` is the largest allowed share of blunder positions
    where the chooser played a forbidden move. ``min_best_move_rate`` is the
    smallest allowed share of best-move positions where the chooser played
    an accepted move.
    """

    max_blunder_rate: float
    min_best_move_rate: float


# PROVISIONAL bounds, keyed by bucket id. Lower Chess.com buckets may miss
# more. Replace these numbers after scoring held-out human games per band.
PROVISIONAL_BOUNDS_ARE_PROVISIONAL = True
PROVISIONAL_BOUNDS_NOTE = (
    "PROVISIONAL: numeric suite bounds are placeholders keyed by Chess.com "
    "bucket id. Lower buckets may miss more. Set the final numbers from "
    "held-out games of real players in each band, not from engine-perfect play."
)
PROVISIONAL_BUCKET_BOUNDS: dict[str, SuiteBounds] = {
    BUCKET_UNDER_700: SuiteBounds(max_blunder_rate=0.50, min_best_move_rate=0.30),
    BUCKET_700_1000: SuiteBounds(max_blunder_rate=0.40, min_best_move_rate=0.40),
    BUCKET_1000_1300: SuiteBounds(max_blunder_rate=0.32, min_best_move_rate=0.50),
    BUCKET_1300_1600: SuiteBounds(max_blunder_rate=0.24, min_best_move_rate=0.60),
    BUCKET_1600_1900: SuiteBounds(max_blunder_rate=0.16, min_best_move_rate=0.70),
    BUCKET_1900_2200: SuiteBounds(max_blunder_rate=0.10, min_best_move_rate=0.80),
    BUCKET_OVER_2200: SuiteBounds(max_blunder_rate=0.06, min_best_move_rate=0.88),
}


@dataclass(frozen=True)
class SuitePosition:
    """One scored position in the suite."""

    id: str
    fen: str
    kind: str
    forbidden_ucis: tuple[str, ...] = ()
    accepted_ucis: tuple[str, ...] = ()


@dataclass(frozen=True)
class PositionScore:
    """Chooser result on one suite position."""

    position_id: str
    kind: str
    chosen_uci: str | None
    passed: bool
    reason: str


@dataclass(frozen=True)
class SuiteEvaluation:
    """Counts and pass/fail for one chooser against one rating bucket."""

    bucket_id: str
    n_positions: int
    n_blunder: int
    n_best: int
    n_blunder_failed: int
    n_best_hit: int
    blunder_rate: float
    best_move_rate: float
    max_blunder_rate: float
    min_best_move_rate: float
    passed: bool
    bounds_provisional: bool
    position_scores: tuple[PositionScore, ...]


class PositionSuiteError(ValueError):
    """Invalid suite fixture, bucket id, or chooser output."""


def default_fixture_path() -> Path:
    """Return the packaged starter fixture path."""
    return DEFAULT_FIXTURE_PATH


def bounds_for_bucket(
    bucket_id: str,
    *,
    bounds: Mapping[str, SuiteBounds] | None = None,
) -> SuiteBounds:
    """Return bounds for ``bucket_id``. Defaults to the provisional table."""
    table = PROVISIONAL_BUCKET_BOUNDS if bounds is None else bounds
    try:
        return table[bucket_id]
    except KeyError as exc:
        known = ", ".join(table)
        raise PositionSuiteError(
            f"Unknown rating bucket {bucket_id!r}. Known buckets: {known}"
        ) from exc


def load_suite(path: str | Path | None = None) -> tuple[SuitePosition, ...]:
    """Load and validate a JSON suite fixture.

    The loader accepts the product target of about 100 positions and does
    not cap the fixture at the starter-set size.
    """
    fixture_path = Path(path) if path is not None else DEFAULT_FIXTURE_PATH
    try:
        raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PositionSuiteError(f"Suite fixture not found: {fixture_path}") from exc
    except json.JSONDecodeError as exc:
        raise PositionSuiteError(f"Suite fixture is not valid JSON: {fixture_path}") from exc
    return parse_suite_payload(raw)


def parse_suite_payload(raw: Any) -> tuple[SuitePosition, ...]:
    """Validate a decoded fixture payload and return suite positions."""
    if not isinstance(raw, dict):
        raise PositionSuiteError("Suite fixture must be a JSON object")
    records = raw.get("positions")
    if not isinstance(records, list) or not records:
        raise PositionSuiteError("Suite fixture must contain a non-empty positions list")

    positions: list[SuitePosition] = []
    seen_ids: set[str] = set()
    seen_fens: set[str] = set()
    for index, record in enumerate(records):
        position = _parse_position(record, index=index)
        if position.id in seen_ids:
            raise PositionSuiteError(f"Duplicate suite position id {position.id!r}")
        if position.fen in seen_fens:
            raise PositionSuiteError(f"Duplicate suite FEN for id {position.id!r}")
        seen_ids.add(position.id)
        seen_fens.add(position.fen)
        positions.append(position)
    return tuple(positions)


def score_position(position: SuitePosition, chosen_uci: str | None) -> PositionScore:
    """Score one chosen UCI against a suite position."""
    board = chess.Board(position.fen)
    legal = {move.uci() for move in board.legal_moves}
    if not chosen_uci or chosen_uci not in legal:
        return PositionScore(
            position_id=position.id,
            kind=position.kind,
            chosen_uci=chosen_uci,
            passed=False,
            reason="illegal_or_missing_move",
        )
    if position.kind == KIND_BLUNDER:
        failed = chosen_uci in position.forbidden_ucis
        return PositionScore(
            position_id=position.id,
            kind=position.kind,
            chosen_uci=chosen_uci,
            passed=not failed,
            reason="played_forbidden_blunder" if failed else "avoided_forbidden_blunder",
        )
    hit = chosen_uci in position.accepted_ucis
    return PositionScore(
        position_id=position.id,
        kind=position.kind,
        chosen_uci=chosen_uci,
        passed=hit,
        reason="played_accepted_best" if hit else "missed_accepted_best",
    )


def evaluate_suite(
    chooser: Chooser,
    bucket_id: str,
    *,
    positions: Sequence[SuitePosition] | None = None,
    fixture_path: str | Path | None = None,
    bounds: Mapping[str, SuiteBounds] | None = None,
) -> SuiteEvaluation:
    """Run ``chooser`` on the suite and score it against ``bucket_id`` bounds.

    ``chooser`` is called as ``chooser(board)`` and must return a UCI move
    (or a ``chess.Move``). The board passed in is a copy of the suite
    position. Illegal or missing choices fail that position.
    """
    suite = tuple(positions) if positions is not None else load_suite(fixture_path)
    if not suite:
        raise PositionSuiteError("Cannot evaluate an empty position suite")
    bucket_bounds = bounds_for_bucket(bucket_id, bounds=bounds)

    logger.info("Position suite start bucket=%s positions=%s", bucket_id, len(suite))
    scores: list[PositionScore] = []
    for index, position in enumerate(suite, start=1):
        board = chess.Board(position.fen)
        chosen = _chosen_uci(chooser, board)
        scores.append(score_position(position, chosen))
        if index == len(suite) or index % SUITE_PROGRESS_EVERY == 0:
            logger.info(
                "Position suite progress bucket=%s done=%s/%s",
                bucket_id,
                index,
                len(suite),
            )

    n_blunder = sum(1 for position in suite if position.kind == KIND_BLUNDER)
    n_best = sum(1 for position in suite if position.kind == KIND_BEST)
    n_blunder_failed = sum(1 for score in scores if score.kind == KIND_BLUNDER and not score.passed)
    n_best_hit = sum(1 for score in scores if score.kind == KIND_BEST and score.passed)
    blunder_rate = (n_blunder_failed / n_blunder) if n_blunder else 0.0
    best_move_rate = (n_best_hit / n_best) if n_best else 1.0
    passed = (
        blunder_rate <= bucket_bounds.max_blunder_rate
        and best_move_rate >= bucket_bounds.min_best_move_rate
    )
    using_provisional = bounds is None
    return SuiteEvaluation(
        bucket_id=bucket_id,
        n_positions=len(suite),
        n_blunder=n_blunder,
        n_best=n_best,
        n_blunder_failed=n_blunder_failed,
        n_best_hit=n_best_hit,
        blunder_rate=blunder_rate,
        best_move_rate=best_move_rate,
        max_blunder_rate=bucket_bounds.max_blunder_rate,
        min_best_move_rate=bucket_bounds.min_best_move_rate,
        passed=passed,
        bounds_provisional=using_provisional and PROVISIONAL_BOUNDS_ARE_PROVISIONAL,
        position_scores=tuple(scores),
    )


def _parse_position(record: Any, *, index: int) -> SuitePosition:
    if not isinstance(record, dict):
        raise PositionSuiteError(f"Suite position {index} must be an object")
    position_id = record.get("id")
    fen = record.get("fen")
    kind = record.get("kind")
    if not isinstance(position_id, str) or not position_id.strip():
        raise PositionSuiteError(f"Suite position {index} is missing a string id")
    if not isinstance(fen, str) or not fen.strip():
        raise PositionSuiteError(f"Suite position {position_id!r} is missing a FEN")
    if kind not in SUITE_KINDS:
        raise PositionSuiteError(
            f"Suite position {position_id!r} has kind {kind!r}; expected 'blunder' or 'best'"
        )

    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise PositionSuiteError(f"Suite position {position_id!r} has an invalid FEN") from exc
    if not board.is_valid():
        raise PositionSuiteError(f"Suite position {position_id!r} has an illegal FEN")
    if board.is_game_over():
        raise PositionSuiteError(f"Suite position {position_id!r} is already finished")

    legal = {move.uci() for move in board.legal_moves}
    forbidden = _uci_tuple(
        record.get("forbidden_ucis"), field="forbidden_ucis", position_id=position_id
    )
    accepted = _uci_tuple(
        record.get("accepted_ucis"), field="accepted_ucis", position_id=position_id
    )

    if kind == KIND_BLUNDER:
        if not forbidden:
            raise PositionSuiteError(
                f"Blunder position {position_id!r} needs a non-empty forbidden_ucis list"
            )
        if accepted:
            raise PositionSuiteError(f"Blunder position {position_id!r} must not set accepted_ucis")
        _require_legal_ucis(forbidden, legal, position_id=position_id, field="forbidden_ucis")
        if set(forbidden) == legal:
            raise PositionSuiteError(f"Blunder position {position_id!r} forbids every legal move")
        return SuitePosition(
            id=position_id.strip(),
            fen=board.fen(),
            kind=KIND_BLUNDER,
            forbidden_ucis=forbidden,
        )

    if not accepted:
        raise PositionSuiteError(
            f"Best-move position {position_id!r} needs a non-empty accepted_ucis list"
        )
    if forbidden:
        raise PositionSuiteError(f"Best-move position {position_id!r} must not set forbidden_ucis")
    _require_legal_ucis(accepted, legal, position_id=position_id, field="accepted_ucis")
    return SuitePosition(
        id=position_id.strip(),
        fen=board.fen(),
        kind=KIND_BEST,
        accepted_ucis=accepted,
    )


def _uci_tuple(value: Any, *, field: str, position_id: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise PositionSuiteError(
            f"Suite position {position_id!r} field {field} must be a list of UCI strings"
        )
    cleaned = tuple(item.strip() for item in value if item.strip())
    if len(cleaned) != len(set(cleaned)):
        raise PositionSuiteError(f"Suite position {position_id!r} field {field} has duplicate UCIs")
    return cleaned


def _require_legal_ucis(
    ucis: Sequence[str],
    legal: set[str],
    *,
    position_id: str,
    field: str,
) -> None:
    illegal = [uci for uci in ucis if uci not in legal]
    if illegal:
        raise PositionSuiteError(
            f"Suite position {position_id!r} field {field} has illegal UCIs: {illegal}"
        )


def _chosen_uci(chooser: Chooser, board: chess.Board) -> str | None:
    choice = chooser(board.copy(stack=False))
    if choice is None:
        return None
    if isinstance(choice, chess.Move):
        return choice.uci()
    text = str(choice).strip()
    return text or None
