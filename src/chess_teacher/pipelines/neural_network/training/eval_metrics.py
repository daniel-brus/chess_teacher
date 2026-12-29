"""Stratified candidate-style eval metrics for offline experiments.

Reports overall top-1 / top-3 plus SF-agree and SF-disagree subsets.
See ``.agents/docs/ml-training-roadmap.md`` Phase 1.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from chess_teacher.pipelines.neural_network.data.create_training_set import (
    TrainingBatch,
    TrainingDatum,
)
from chess_teacher.pipelines.neural_network.model.candidate_eval import MAX_CANDIDATES
from chess_teacher.pipelines.neural_network.model.ply_weights import (
    candidate_style_sample_weights,
    candidate_style_weight_factors,
    labeled_delta_vs_best_pawns,
    normalize_sample_weights,
    user_not_sf_best_mask,
)
from chess_teacher.utils.logging import get_logger

logger = get_logger()

# Packing move_feats (N x 128 x 55) + board/state for a full registry-val set OOMs
# laptop/k3d jobs (~120k moves). Score in chunks; metrics merge exactly.
EVAL_PACK_CHUNK_SIZE = 4_000
# model.predict on a whole chunk copies that NumPy block into TensorFlow.
# Feed this many rows at a time so the copy stays one training batch.
PREDICT_BATCH_ROWS = 64

PHASE_OPENING = "opening"
PHASE_MIDDLE = "middle"
PHASE_ENDGAME = "endgame"
GAME_PHASES: tuple[str, ...] = (PHASE_OPENING, PHASE_MIDDLE, PHASE_ENDGAME)


@dataclass(frozen=True)
class EvalMetrics:
    """Candidate-style top-k metrics on one eval set."""

    top1_overall: float
    top3_overall: float
    top1_sf_agree: float | None
    top3_sf_agree: float | None
    top1_sf_disagree: float | None
    top3_sf_disagree: float | None
    top1_overall_weighted: float
    n_eval: int
    n_dropped: int
    n_sf_agree: int
    n_sf_disagree: int
    sf_disagree_frac: float
    # Mean/median pawn gap of the model's chosen move versus Stockfish's best.
    # 0 = picked the engine's best move. Negative = worse, in pawns (user POV).
    sf_delta_mean_pawns: float = 0.0
    sf_delta_median_pawns: float = 0.0
    top3_overall_weighted: float = 0.0
    sf_delta_mean_pawns_weighted: float = 0.0
    sf_delta_median_pawns_weighted: float = 0.0
    top1_sf_agree_weighted: float | None = None
    top3_sf_agree_weighted: float | None = None
    top1_sf_disagree_weighted: float | None = None
    top3_sf_disagree_weighted: float | None = None

    def as_dict(self) -> dict[str, float]:
        out: dict[str, float] = {
            "top1_overall": self.top1_overall,
            "top3_overall": self.top3_overall,
            "top1_overall_weighted": self.top1_overall_weighted,
            "top3_overall_weighted": self.top3_overall_weighted,
            "n_eval": float(self.n_eval),
            "n_dropped": float(self.n_dropped),
            "n_sf_agree": float(self.n_sf_agree),
            "n_sf_disagree": float(self.n_sf_disagree),
            "sf_disagree_frac": self.sf_disagree_frac,
            "sf_delta_mean_pawns": self.sf_delta_mean_pawns,
            "sf_delta_median_pawns": self.sf_delta_median_pawns,
            "sf_delta_mean_pawns_weighted": self.sf_delta_mean_pawns_weighted,
            "sf_delta_median_pawns_weighted": self.sf_delta_median_pawns_weighted,
        }
        if self.top1_sf_agree is not None:
            out["top1_sf_agree"] = self.top1_sf_agree
        if self.top3_sf_agree is not None:
            out["top3_sf_agree"] = self.top3_sf_agree
        if self.top1_sf_disagree is not None:
            out["top1_sf_disagree"] = self.top1_sf_disagree
        if self.top3_sf_disagree is not None:
            out["top3_sf_disagree"] = self.top3_sf_disagree
        if self.top1_sf_agree_weighted is not None:
            out["top1_sf_agree_weighted"] = self.top1_sf_agree_weighted
        if self.top3_sf_agree_weighted is not None:
            out["top3_sf_agree_weighted"] = self.top3_sf_agree_weighted
        if self.top1_sf_disagree_weighted is not None:
            out["top1_sf_disagree_weighted"] = self.top1_sf_disagree_weighted
        if self.top3_sf_disagree_weighted is not None:
            out["top3_sf_disagree_weighted"] = self.top3_sf_disagree_weighted
        return out


KEEP_TRAINING_PARENT_MIN_DELTA = 0.002


def keep_training_parent(
    candidate: EvalMetrics,
    parent: EvalMetrics,
    *,
    min_delta: float = KEEP_TRAINING_PARENT_MIN_DELTA,
) -> tuple[bool, str]:
    """Whether ``candidate`` should become the next train parent.

    Production promote (personal-bot base) still wants a *large* margin.
    This gate only blocks a **step back** or **sideways** update:

    - Step back: overall top1 or agree_t1 lower than parent.
    - Sideways: neither overall top1 nor disagree_t1 rose by ``min_delta``.
    - Keep: no step back, and at least one of those two rose by ``min_delta``.
    """
    if candidate.top1_overall < parent.top1_overall:
        return False, (
            f"step back overall top1 {candidate.top1_overall:.6f} < {parent.top1_overall:.6f}"
        )
    if (
        candidate.top1_sf_agree is not None
        and parent.top1_sf_agree is not None
        and candidate.top1_sf_agree < parent.top1_sf_agree
    ):
        return False, (
            f"step back agree_t1 {candidate.top1_sf_agree:.6f} < {parent.top1_sf_agree:.6f}"
        )
    top1_up = candidate.top1_overall >= parent.top1_overall + min_delta
    disagree_up = (
        candidate.top1_sf_disagree is not None
        and parent.top1_sf_disagree is not None
        and candidate.top1_sf_disagree >= parent.top1_sf_disagree + min_delta
    )
    if top1_up or disagree_up:
        return True, (
            f"keep top1={candidate.top1_overall:.6f} "
            f"disagree_t1={candidate.top1_sf_disagree} "
            f"(min_delta={min_delta})"
        )
    return False, (
        f"sideways top1 {candidate.top1_overall:.6f} vs {parent.top1_overall:.6f}, "
        f"disagree_t1 {candidate.top1_sf_disagree} vs {parent.top1_sf_disagree} "
        f"(min_delta={min_delta})"
    )


@dataclass(frozen=True)
class DatumEvalDetail:
    """Per-kept-datum eval flags for phase error shortlists (E10-E11)."""

    game_id: str
    ply: int
    fen_before: str
    phase: str | None
    top1_hit: bool
    sf_disagree: bool


def phase_from_features(features: dict[str, Any]) -> str | None:
    """Map state flags to opening / middle / endgame. First match wins."""
    if features.get("is_opening"):
        return PHASE_OPENING
    if features.get("is_middle_game"):
        return PHASE_MIDDLE
    if features.get("is_end_game"):
        return PHASE_ENDGAME
    return None


def slice_datums_by_phase(
    datums: list[TrainingDatum],
    phase: str,
) -> list[TrainingDatum]:
    """Return datums whose features match ``phase`` (see ``phase_from_features``)."""
    return [d for d in datums if phase_from_features(d.features) == phase]


def _topk_hits(
    logits: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    *,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    masked = np.where(mask > 0.5, logits, -np.inf)
    y_index = np.asarray(labels, dtype=np.int64)
    top1 = np.argmax(masked, axis=1) == y_index
    k3 = min(3, max_candidates)
    part3 = np.argpartition(masked, -k3, axis=1)[:, -k3:]
    top3 = np.any(part3 == y_index.reshape(-1, 1), axis=1)
    return top1, top3


def _mean_or_none(hits: np.ndarray, selector: np.ndarray) -> float | None:
    idx = np.flatnonzero(selector)
    if idx.size == 0:
        return None
    return float(np.mean(hits[idx]))


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean. A non-positive weight total falls back to the plain mean."""
    values_f = np.asarray(values, dtype=np.float64)
    weights_f = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(weights_f))
    if total <= 0.0:
        return float(np.mean(values_f)) if values_f.size else 0.0
    return float(np.sum(values_f * weights_f) / total)


def _weighted_mean_or_none(
    values: np.ndarray,
    weights: np.ndarray,
    selector: np.ndarray,
) -> float | None:
    idx = np.flatnonzero(selector)
    if idx.size == 0:
        return None
    return _weighted_mean(values[idx], weights[idx])


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median. Equal weights match ``np.median``, including even counts."""
    values_f = np.asarray(values, dtype=np.float64)
    weights_f = np.asarray(weights, dtype=np.float64)
    if values_f.size == 0:
        return 0.0
    total = float(np.sum(weights_f))
    if total <= 0.0:
        return float(np.median(values_f))
    order = np.argsort(values_f, kind="mergesort")
    ordered = values_f[order]
    cdf = np.cumsum(weights_f[order])
    half = 0.5 * total
    idx = int(np.searchsorted(cdf, half, side="left"))
    idx = min(max(idx, 0), ordered.size - 1)
    if float(cdf[idx]) == half and idx + 1 < ordered.size:
        return float(0.5 * (ordered[idx] + ordered[idx + 1]))
    return float(ordered[idx])


@dataclass(frozen=True)
class _WeightedScores:
    """Training-weight variants. Slice weights are those rows' training weights."""

    top1_overall: float
    top3_overall: float
    top1_sf_agree: float | None
    top3_sf_agree: float | None
    top1_sf_disagree: float | None
    top3_sf_disagree: float | None
    sf_delta_mean_pawns: float
    sf_delta_median_pawns: float


def _weighted_fields(
    *,
    top1: np.ndarray,
    top3: np.ndarray,
    agree: np.ndarray,
    disagree: np.ndarray,
    weights: np.ndarray,
    sf_delta: np.ndarray,
) -> _WeightedScores:
    return _WeightedScores(
        top1_overall=_weighted_mean(top1, weights),
        top3_overall=_weighted_mean(top3, weights),
        top1_sf_agree=_weighted_mean_or_none(top1, weights, agree),
        top3_sf_agree=_weighted_mean_or_none(top3, weights, agree),
        top1_sf_disagree=_weighted_mean_or_none(top1, weights, disagree),
        top3_sf_disagree=_weighted_mean_or_none(top3, weights, disagree),
        sf_delta_mean_pawns=_weighted_mean(sf_delta, weights),
        sf_delta_median_pawns=_weighted_median(sf_delta, weights),
    )


def predicted_sf_delta_pawns(
    logits: np.ndarray,
    mask: np.ndarray,
    move_feats: np.ndarray,
) -> np.ndarray:
    """Pawn gap of each row's argmax move versus Stockfish's best (user POV).

    ``0`` is the engine's best legal move. Negative values are pawns worse.
    """
    masked = np.where(np.asarray(mask) > 0.5, np.asarray(logits, dtype=np.float64), -np.inf)
    chosen = np.argmax(masked, axis=1)
    return labeled_delta_vs_best_pawns(move_feats, chosen)


def compute_candidate_style_metrics(
    *,
    logits: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    move_feats: np.ndarray,
    plies: list[int] | np.ndarray,
    n_input: int,
    max_candidates: int = MAX_CANDIDATES,
) -> EvalMetrics:
    """Score packed candidate tensors (no model — useful for unit tests)."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    if logits_arr.ndim != 2 or logits_arr.shape[1] != max_candidates:
        raise ValueError(f"Unexpected logits shape {logits_arr.shape}")

    top1, top3 = _topk_hits(logits_arr, mask, labels, max_candidates=max_candidates)
    disagree = user_not_sf_best_mask(move_feats, labels)
    agree = ~disagree
    sf_delta = predicted_sf_delta_pawns(logits_arr, mask, move_feats)

    weights = candidate_style_sample_weights(plies, move_feats, labels)
    weighted = _weighted_fields(
        top1=top1,
        top3=top3,
        agree=agree,
        disagree=disagree,
        weights=weights,
        sf_delta=sf_delta,
    )

    return EvalMetrics(
        top1_overall=float(np.mean(top1)),
        top3_overall=float(np.mean(top3)),
        top1_sf_agree=_mean_or_none(top1, agree),
        top3_sf_agree=_mean_or_none(top3, agree),
        top1_sf_disagree=_mean_or_none(top1, disagree),
        top3_sf_disagree=_mean_or_none(top3, disagree),
        n_eval=len(labels),
        n_dropped=int(n_input) - len(labels),
        n_sf_agree=int(np.sum(agree)),
        n_sf_disagree=int(np.sum(disagree)),
        sf_disagree_frac=float(np.mean(disagree)),
        sf_delta_mean_pawns=float(np.mean(sf_delta)),
        sf_delta_median_pawns=float(np.median(sf_delta)),
        top1_overall_weighted=weighted.top1_overall,
        top3_overall_weighted=weighted.top3_overall,
        sf_delta_mean_pawns_weighted=weighted.sf_delta_mean_pawns,
        sf_delta_median_pawns_weighted=weighted.sf_delta_median_pawns,
        top1_sf_agree_weighted=weighted.top1_sf_agree,
        top3_sf_agree_weighted=weighted.top3_sf_agree,
        top1_sf_disagree_weighted=weighted.top1_sf_disagree,
        top3_sf_disagree_weighted=weighted.top3_sf_disagree,
    )


def _model_input_names(model: Any) -> set[str]:
    names: set[str] = set()
    try:
        inputs = model.inputs
    except Exception:
        return names
    if not inputs:
        return names
    for inp in inputs:
        raw = getattr(inp, "name", "") or ""
        names.add(raw.split(":")[0])
    return names


def _predict_mapped(
    model: Any,
    n: int,
    feed_at: Callable[[int, int], dict[str, np.ndarray]],
    *,
    batch_size: int = PREDICT_BATCH_ROWS,
) -> np.ndarray:
    """Run ``model.predict`` on row slices so TensorFlow never copies all of ``n``."""
    if n < 1:
        return np.zeros((0,), dtype=np.float64)
    bs = max(1, int(batch_size))
    parts: list[np.ndarray] = []
    for start in range(0, n, bs):
        end = min(n, start + bs)
        parts.append(np.asarray(model.predict(feed_at(start, end), verbose=0), dtype=np.float64))
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=0)


def predict_candidate_logits(
    model: Any,
    kept_datums: list[TrainingDatum],
    move_feats: np.ndarray,
    *,
    batch_size: int = PREDICT_BATCH_ROWS,
) -> np.ndarray:
    """``model.predict`` for flat-state and/or hybrid-board candidate models."""
    names = _model_input_names(model)
    n = int(np.asarray(move_feats).shape[0])
    board: np.ndarray | None = None
    state: np.ndarray | None = None
    if "board" in names:
        from chess_teacher.pipelines.neural_network.model.board_tensor import pack_board_tensors

        board = pack_board_tensors(kept_datums)
    needs_state = "state" in names or board is None
    if needs_state:
        state = TrainingBatch(kept_datums).state_matrix()

    def feed_at(start: int, end: int) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {"move_feats": move_feats[start:end]}
        if board is not None:
            feed["board"] = board[start:end]
        if state is not None and ("state" in names or board is None):
            feed["state"] = state[start:end]
        return feed

    return _predict_mapped(model, n, feed_at, batch_size=batch_size)


@dataclass(frozen=True)
class PackedCandidateEval:
    """Candidate tensors packed once for repeated model.eval (multi-round A/B)."""

    kept_datums: list[TrainingDatum]
    feats: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    state: np.ndarray
    board: np.ndarray
    n_input: int
    max_candidates: int


def pack_datums_for_eval(
    datums: list[TrainingDatum],
    *,
    max_candidates: int = MAX_CANDIDATES,
) -> PackedCandidateEval:
    """Pack move_feats / state / board once; reuse across MLP and hybrid predicts."""
    if not datums:
        raise ValueError("pack_datums_for_eval requires a non-empty datum list")
    batch = TrainingBatch(datums)
    feats, mask, labels, kept = batch.candidate_style_targets()
    if not kept:
        raise ValueError(
            "pack_datums_for_eval: no datums with usable candidate_evaluations "
            "(user move must be in evals)"
        )
    kept_datums = [datums[i] for i in kept]
    from chess_teacher.pipelines.neural_network.model.board_tensor import pack_board_tensors

    return PackedCandidateEval(
        kept_datums=kept_datums,
        feats=feats,
        mask=mask,
        labels=labels,
        state=TrainingBatch(kept_datums).state_matrix(),
        board=pack_board_tensors(kept_datums),
        n_input=len(datums),
        max_candidates=max_candidates,
    )


def _predict_packed_logits(
    model: Any,
    packed: PackedCandidateEval,
    *,
    batch_size: int = PREDICT_BATCH_ROWS,
) -> np.ndarray:
    names = _model_input_names(model)
    n = int(packed.feats.shape[0])

    def feed_at(start: int, end: int) -> dict[str, np.ndarray]:
        feed: dict[str, np.ndarray] = {"move_feats": packed.feats[start:end]}
        if "board" in names:
            feed["board"] = packed.board[start:end]
        if "state" in names:
            feed["state"] = packed.state[start:end]
        if "board" not in feed and "state" not in feed:
            feed["state"] = packed.state[start:end]
        return feed

    return _predict_mapped(model, n, feed_at, batch_size=batch_size)


def evaluate_packed(model: Any, packed: PackedCandidateEval) -> EvalMetrics:
    """Score a model using pre-packed val tensors (board + state)."""
    logits = _predict_packed_logits(model, packed)
    return compute_candidate_style_metrics(
        logits=logits,
        mask=packed.mask,
        labels=packed.labels,
        move_feats=packed.feats,
        plies=[d.ply for d in packed.kept_datums],
        n_input=packed.n_input,
        max_candidates=packed.max_candidates,
    )


def _metrics_from_hit_buffers(
    *,
    top1: np.ndarray,
    top3: np.ndarray,
    disagree: np.ndarray,
    weights: np.ndarray,
    sf_delta_pawns: np.ndarray,
    n_input: int,
) -> EvalMetrics:
    """Build ``EvalMetrics`` from per-kept-row buffers (no logits retained)."""
    if top1.size == 0:
        raise ValueError(
            "evaluate_datums: no datums with usable candidate_evaluations "
            "(user move must be in evals)"
        )
    agree = ~disagree
    weighted = _weighted_fields(
        top1=top1,
        top3=top3,
        agree=agree,
        disagree=disagree,
        weights=weights,
        sf_delta=sf_delta_pawns,
    )
    return EvalMetrics(
        top1_overall=float(np.mean(top1)),
        top3_overall=float(np.mean(top3)),
        top1_sf_agree=_mean_or_none(top1, agree),
        top3_sf_agree=_mean_or_none(top3, agree),
        top1_sf_disagree=_mean_or_none(top1, disagree),
        top3_sf_disagree=_mean_or_none(top3, disagree),
        n_eval=int(top1.size),
        n_dropped=int(n_input) - int(top1.size),
        n_sf_agree=int(np.sum(agree)),
        n_sf_disagree=int(np.sum(disagree)),
        sf_disagree_frac=float(np.mean(disagree)),
        sf_delta_mean_pawns=float(np.mean(sf_delta_pawns)),
        sf_delta_median_pawns=float(np.median(sf_delta_pawns)),
        top1_overall_weighted=weighted.top1_overall,
        top3_overall_weighted=weighted.top3_overall,
        sf_delta_mean_pawns_weighted=weighted.sf_delta_mean_pawns,
        sf_delta_median_pawns_weighted=weighted.sf_delta_median_pawns,
        top1_sf_agree_weighted=weighted.top1_sf_agree,
        top3_sf_agree_weighted=weighted.top3_sf_agree,
        top1_sf_disagree_weighted=weighted.top1_sf_disagree,
        top3_sf_disagree_weighted=weighted.top3_sf_disagree,
    )


def score_models_on_datums(
    models: Mapping[str, Any],
    datums: list[TrainingDatum],
    *,
    chunk_size: int = EVAL_PACK_CHUNK_SIZE,
    max_candidates: int = MAX_CANDIDATES,
) -> dict[str, EvalMetrics]:
    """Pack+score in chunks so full registry-val never materializes at once.

    Each chunk is packed once and scored for every model (same tensors).
    Hit buffers stay O(n_eval); packed tensors stay O(chunk_size).
    """
    if not models:
        raise ValueError("score_models_on_datums requires at least one model")
    if not datums:
        raise ValueError("score_models_on_datums requires a non-empty datum list")

    chunk_size = max(1, int(chunk_size))
    n_input = len(datums)
    keys = list(models.keys())
    top1_parts: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    top3_parts: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    delta_parts: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    disagree_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []

    n_chunks = (n_input + chunk_size - 1) // chunk_size
    for chunk_i, start in enumerate(range(0, n_input, chunk_size)):
        chunk = datums[start : start + chunk_size]
        try:
            packed = pack_datums_for_eval(chunk, max_candidates=max_candidates)
        except ValueError:
            logger.info(
                "Eval chunk %s/%s dropped entirely (n_in=%s)",
                chunk_i + 1,
                n_chunks,
                len(chunk),
            )
            continue

        disagree = user_not_sf_best_mask(packed.feats, packed.labels)
        # Raw factors, then one normalize over the full eval set. Normalizing
        # each chunk would make later plies weigh the same as early ones.
        weight_factors = candidate_style_weight_factors(
            [d.ply for d in packed.kept_datums],
            packed.feats,
            packed.labels,
        )
        disagree_parts.append(np.asarray(disagree, dtype=bool))
        weight_parts.append(np.asarray(weight_factors, dtype=np.float64))

        for key in keys:
            logits = _predict_packed_logits(models[key], packed)
            top1, top3 = _topk_hits(
                logits,
                packed.mask,
                packed.labels,
                max_candidates=packed.max_candidates,
            )
            top1_parts[key].append(np.asarray(top1, dtype=bool))
            top3_parts[key].append(np.asarray(top3, dtype=bool))
            delta_parts[key].append(predicted_sf_delta_pawns(logits, packed.mask, packed.feats))

        logger.info(
            "Eval chunk %s/%s kept=%s / chunk_in=%s",
            chunk_i + 1,
            n_chunks,
            len(packed.labels),
            len(chunk),
        )
        del packed

    if not disagree_parts:
        raise ValueError(
            "evaluate_datums: no datums with usable candidate_evaluations "
            "(user move must be in evals)"
        )

    disagree_all = np.concatenate(disagree_parts)
    weights_all = np.asarray(
        normalize_sample_weights(np.concatenate(weight_parts)),
        dtype=np.float64,
    )
    out: dict[str, EvalMetrics] = {}
    for key in keys:
        out[key] = _metrics_from_hit_buffers(
            top1=np.concatenate(top1_parts[key]),
            top3=np.concatenate(top3_parts[key]),
            disagree=disagree_all,
            weights=weights_all,
            sf_delta_pawns=np.concatenate(delta_parts[key]),
            n_input=n_input,
        )
    return out


def evaluate_datums(
    model: Any,
    datums: list[TrainingDatum],
    *,
    max_candidates: int = MAX_CANDIDATES,
    chunk_size: int = EVAL_PACK_CHUNK_SIZE,
) -> EvalMetrics:
    """Run ``model.predict`` on datums and return stratified metrics.

    Large lists are scored in ``chunk_size`` packs to bound peak memory.
    """
    scored = score_models_on_datums(
        {"model": model},
        datums,
        chunk_size=chunk_size,
        max_candidates=max_candidates,
    )
    return scored["model"]


def evaluate_model_uri(
    model_uri: str,
    datums: list[TrainingDatum],
    *,
    max_candidates: int = MAX_CANDIDATES,
    tracker: Any | None = None,
) -> EvalMetrics:
    """Load a candidate-style artifact and score stratified metrics on ``datums``."""
    from chess_teacher.pipelines.neural_network.model.train import load_candidate_style_from_uri

    model = load_candidate_style_from_uri(
        model_uri,
        tracker=tracker,
        max_candidates=max_candidates,
    )
    return evaluate_datums(model, datums, max_candidates=max_candidates)


def _signed_delta(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return float(candidate) - float(baseline)


def format_eval_delta(
    candidate: EvalMetrics,
    baseline: EvalMetrics,
    *,
    candidate_name: str = "candidate",
    baseline_name: str = "production",
) -> str:
    """Printable deltas (candidate - baseline). Does not decide promotion."""

    def _fmt(value: float | None) -> str:
        if value is None:
            return "n/a"
        return f"{value:+.4f}"

    d_top1 = _signed_delta(candidate.top1_overall, baseline.top1_overall)
    d_dis = _signed_delta(candidate.top1_sf_disagree, baseline.top1_sf_disagree)
    d_dis3 = _signed_delta(candidate.top3_sf_disagree, baseline.top3_sf_disagree)
    d_agr = _signed_delta(candidate.top1_sf_agree, baseline.top1_sf_agree)
    beat_top1 = d_top1 is not None and d_top1 >= 0.0
    beat_dis = d_dis is not None and d_dis >= 0.0
    beat_dis3 = d_dis3 is not None and d_dis3 >= 0.0
    agree_ok = d_agr is None or d_agr >= -0.03
    return (
        f"delta ({candidate_name} - {baseline_name}) "
        f"top1={_fmt(d_top1)} agree_t1={_fmt(d_agr)} "
        f"disagree_t1={_fmt(d_dis)} disagree_t3={_fmt(d_dis3)} "
        f"informational_beats_top1={str(beat_top1).lower()} "
        f"informational_beats_disagree={str(beat_dis).lower()} "
        f"informational_beats_disagree_t3={str(beat_dis3).lower()} "
        f"agree_guardrail_ok={str(agree_ok).lower()}"
    )


def format_eval_metrics(name: str, metrics: EvalMetrics) -> str:
    """Single-line human-readable summary for scripts."""
    agree_t1 = f"{metrics.top1_sf_agree:.4f}" if metrics.top1_sf_agree is not None else "n/a"
    agree_t3 = f"{metrics.top3_sf_agree:.4f}" if metrics.top3_sf_agree is not None else "n/a"
    disagree_t1 = (
        f"{metrics.top1_sf_disagree:.4f}" if metrics.top1_sf_disagree is not None else "n/a"
    )
    disagree_t3 = (
        f"{metrics.top3_sf_disagree:.4f}" if metrics.top3_sf_disagree is not None else "n/a"
    )
    return (
        f"{name} top1={metrics.top1_overall:.4f} top3={metrics.top3_overall:.4f} "
        f"agree_t1={agree_t1} agree_t3={agree_t3} "
        f"disagree_t1={disagree_t1} disagree_t3={disagree_t3} "
        f"n={metrics.n_eval} dropped={metrics.n_dropped} "
        f"disagree_frac={metrics.sf_disagree_frac:.3f}"
    )


def format_phase_eval_rows(metrics_by_name: dict[str, EvalMetrics | None]) -> str:
    """Printable overall + phase rows. ``None`` means the slice was empty."""
    lines: list[str] = []
    for name, metrics in metrics_by_name.items():
        if metrics is None:
            lines.append(f"{name} (no datums)")
        else:
            lines.append(format_eval_metrics(name, metrics))
    return "\n".join(lines)


def details_from_packed(
    *,
    logits: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    move_feats: np.ndarray,
    kept_datums: list[TrainingDatum],
    max_candidates: int = MAX_CANDIDATES,
) -> list[DatumEvalDetail]:
    """Per-datum top1 / SF-disagree flags from packed tensors (no model)."""
    top1, _top3 = _topk_hits(logits, mask, labels, max_candidates=max_candidates)
    disagree = user_not_sf_best_mask(move_feats, labels)
    rows: list[DatumEvalDetail] = []
    for i, datum in enumerate(kept_datums):
        rows.append(
            DatumEvalDetail(
                game_id=datum.game_id,
                ply=int(datum.ply),
                fen_before=datum.fen_before,
                phase=phase_from_features(datum.features),
                top1_hit=bool(top1[i]),
                sf_disagree=bool(disagree[i]),
            )
        )
    return rows


def format_error_shortlist(
    details: list[DatumEvalDetail],
    *,
    phase: str = PHASE_ENDGAME,
    require_sf_disagree: bool = True,
    require_top1_miss: bool = True,
    error_limit: int,
) -> str:
    """Text-only shortlist of phase errors (FEN, ply, game_id)."""
    picked: list[DatumEvalDetail] = []
    for row in details:
        if phase is not None and row.phase != phase:
            continue
        if require_sf_disagree and not row.sf_disagree:
            continue
        if require_top1_miss and row.top1_hit:
            continue
        picked.append(row)
        if len(picked) >= error_limit:
            break
    if not picked:
        return f"shortlist phase={phase} (none; cap={error_limit})"
    lines = [
        f"shortlist phase={phase} sf_disagree={require_sf_disagree} "
        f"top1_miss={require_top1_miss} n={len(picked)} cap={error_limit}"
    ]
    for row in picked:
        lines.append(f"  game_id={row.game_id} ply={row.ply} fen={row.fen_before}")
    return "\n".join(lines)


def format_phase_error_report(
    model: Any,
    datums: list[TrainingDatum],
    *,
    error_limit: int,
    max_candidates: int = MAX_CANDIDATES,
) -> str:
    """Overall + 3 phase slices via ``evaluate_datums``, plus endgame error shortlist."""
    overall = evaluate_datums(model, datums, max_candidates=max_candidates)
    by_name: dict[str, EvalMetrics | None] = {"all": overall}
    for phase in GAME_PHASES:
        sliced = slice_datums_by_phase(datums, phase)
        if not sliced:
            by_name[phase] = None
            continue
        try:
            by_name[phase] = evaluate_datums(model, sliced, max_candidates=max_candidates)
        except ValueError:
            by_name[phase] = None

    batch = TrainingBatch(datums)
    feats, mask, labels, kept = batch.candidate_style_targets()
    if not kept:
        return format_phase_eval_rows(by_name)
    kept_datums = [datums[i] for i in kept]
    x_state = TrainingBatch(kept_datums).state_matrix()
    n_kept = len(kept_datums)

    def feed_at(start: int, end: int) -> dict[str, np.ndarray]:
        return {"state": x_state[start:end], "move_feats": feats[start:end]}

    logits = _predict_mapped(model, n_kept, feed_at)
    details = details_from_packed(
        logits=logits,
        mask=mask,
        labels=labels,
        move_feats=feats,
        kept_datums=kept_datums,
        max_candidates=max_candidates,
    )
    return (
        format_phase_eval_rows(by_name)
        + "\n"
        + format_error_shortlist(details, error_limit=error_limit)
    )
