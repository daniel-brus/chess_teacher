"""One-time rating-band baseline job. Does not touch live training tables."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess

from chess_teacher.pipelines.neural_network.candidate_eval import (
    CANDIDATE_STOCKFISH_NODES,
    evaluate_all_legal_after,
)
from chess_teacher.pipelines.neural_network.dump_training import datums_from_sampled_games
from chess_teacher.pipelines.neural_network.lichess_dump_sample import (
    SampledGameRecord,
    sample_lichess_dump,
)
from chess_teacher.pipelines.neural_network.position_suite import evaluate_suite
from chess_teacher.pipelines.neural_network.rating_bands import (
    BASELINE_SPEEDS,
    RATING_BUCKETS,
    TABLE_VERSION,
    BaselineSpeed,
    RatingBucket,
    convert_lichess_rating,
)
from chess_teacher.utils.logging import get_logger

logger = get_logger()

TrainFn = Callable[[list[Any], Path], dict[str, float]]
ChooserFactory = Callable[[Path], Callable[[chess.Board], str]]


def _training_game(game: SampledGameRecord) -> dict[str, object]:
    return {
        "game_id": game.game_id,
        "label_side": game.label_side,
        "label_player": game.label_player,
        "moves": list(game.moves_uci),
    }


def baseline_chains() -> list[tuple[BaselineSpeed, RatingBucket]]:
    return [(speed, bucket) for speed in BASELINE_SPEEDS for bucket in RATING_BUCKETS]


def chain_dir(output_dir: Path, speed: BaselineSpeed, bucket: RatingBucket) -> Path:
    return output_dir / speed.value / bucket.value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _default_train(datums: list[Any], model_path: Path) -> dict[str, float]:
    from chess_teacher.pipelines.neural_network.board_encoder import HybridBoardTrainer

    trainer = HybridBoardTrainer()
    model, metrics = trainer.fit(datums, weights_path=None)
    HybridBoardTrainer.save(model, model_path)
    return metrics


def _model_chooser(model_path: Path) -> Callable[[chess.Board], str]:
    from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot

    bot = NeuralBaselineBot(model_uri=str(model_path), version="v1")

    def choose(board: chess.Board) -> str:
        return bot.choose_move(board).uci()

    return choose


def run_one_baseline(
    *,
    dump_path: Path,
    output_dir: Path,
    speed: BaselineSpeed | str,
    bucket: RatingBucket | str,
    seed: int = 0,
    max_moves: int | None = None,
    train: bool = True,
    run_suite: bool = True,
    train_fn: TrainFn | None = None,
    chooser_factory: ChooserFactory | None = None,
    score_candidates: Callable[[str, int], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Sample, optionally train, and optionally suite-check one baseline chain."""
    speed_e = BaselineSpeed(str(speed))
    bucket_e = RatingBucket(str(bucket))
    target = chain_dir(output_dir, speed_e, bucket_e)
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target / "checkpoint.json"
    model_path = target / "v1.keras"

    sample = sample_lichess_dump(
        dump_path,
        speed=speed_e.value,
        bucket=bucket_e.value,
        convert_rating=lambda rating, game_speed: round(convert_lichess_rating(rating, game_speed)),
        seed=seed,
    )
    games = sample.records
    manifest = dict(sample.manifest)
    manifest["table_version"] = TABLE_VERSION
    manifest["version"] = "v1"
    _write_json(target / "manifest.json", manifest)

    scorer = score_candidates or (
        lambda fen, ply: evaluate_all_legal_after(
            None,
            fen,
            ply=ply,
            num_nodes=CANDIDATE_STOCKFISH_NODES,
        )
    )
    datums = datums_from_sampled_games(
        (_training_game(game) for game in games),
        score_candidates=scorer if train else None,
        max_moves=max_moves,
    )
    state: dict[str, Any] = {
        "speed": speed_e.value,
        "bucket": bucket_e.value,
        "sampled_games": len(games),
        "datums": len(datums),
        "trained": False,
        "suite_passed": None,
        "version": "v1",
    }
    if train:
        if not datums:
            raise ValueError(f"no training moves for {speed_e.value} {bucket_e.value}")
        metrics = (train_fn or _default_train)(datums, model_path)
        state["trained"] = True
        state["metrics"] = metrics
    if run_suite and model_path.exists():
        chooser = (chooser_factory or _model_chooser)(model_path)
        suite = evaluate_suite(chooser, bucket_e.value)
        state["suite_passed"] = bool(suite.passed)
        state["suite"] = {
            "blunder_rate": suite.blunder_rate,
            "best_rate": suite.best_move_rate,
            "passed": suite.passed,
            "bounds_provisional": suite.bounds_provisional,
            "positions": suite.n_positions,
        }
    _write_json(checkpoint, state)
    logger.info(
        "Rating baseline speed=%s bucket=%s games=%s datums=%s trained=%s suite=%s",
        speed_e.value,
        bucket_e.value,
        len(games),
        len(datums),
        state["trained"],
        state["suite_passed"],
    )
    return state


def run_rating_band_job(
    *,
    dump_path: Path,
    output_dir: Path,
    speed: str | None = None,
    bucket: str | None = None,
    seed: int = 0,
    max_moves: int | None = None,
    train: bool = True,
    run_suite: bool = True,
    train_fn: TrainFn | None = None,
    chooser_factory: ChooserFactory | None = None,
    score_candidates: Callable[[str, int], dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    chains = baseline_chains()
    if speed is not None:
        chains = [chain for chain in chains if chain[0].value == speed]
    if bucket is not None:
        chains = [chain for chain in chains if chain[1].value == bucket]
    if not chains:
        raise ValueError("no baseline chains matched the requested speed and bucket")
    results = []
    for chain_speed, chain_bucket in chains:
        results.append(
            run_one_baseline(
                dump_path=dump_path,
                output_dir=output_dir,
                speed=chain_speed,
                bucket=chain_bucket,
                seed=seed,
                max_moves=max_moves,
                train=train,
                run_suite=run_suite,
                train_fn=train_fn,
                chooser_factory=chooser_factory,
                score_candidates=score_candidates,
            )
        )
    _write_json(
        output_dir / "job_manifest.json", {"results": results, "table_version": TABLE_VERSION}
    )
    return results
