"""Rating-band job samples beside live training and writes v1 artifacts."""

from __future__ import annotations

from pathlib import Path

import chess

from chess_teacher.pipelines.neural_network.rating_band_job import run_rating_band_job

_FIXTURE = Path(__file__).parent / "fixtures" / "lichess_dump_sample.pgn"


def test_job_writes_manifest_without_training(tmp_path: Path) -> None:
    results = run_rating_band_job(
        dump_path=_FIXTURE,
        output_dir=tmp_path,
        speed="blitz",
        bucket="1000_1300",
        seed=1,
        train=False,
        run_suite=False,
        score_candidates=lambda fen, ply: {"e2e4": 0.1},
    )
    assert len(results) == 1
    assert results[0]["version"] == "v1"
    assert results[0]["trained"] is False
    assert (tmp_path / "blitz" / "1000_1300" / "manifest.json").is_file()
    assert (tmp_path / "job_manifest.json").is_file()


def test_job_trains_and_scores_suite_with_fakes(tmp_path: Path) -> None:
    def train(datums: list[object], model_path: Path) -> dict[str, float]:
        model_path.write_text("fake-model", encoding="utf-8")
        return {"n_samples": float(len(datums))}

    def chooser_factory(model_path: Path):
        assert model_path.is_file()

        def choose(board: chess.Board) -> str:
            return next(iter(board.legal_moves)).uci()

        return choose

    results = run_rating_band_job(
        dump_path=_FIXTURE,
        output_dir=tmp_path,
        speed="blitz",
        bucket="1000_1300",
        seed=1,
        train=True,
        run_suite=True,
        train_fn=train,
        chooser_factory=chooser_factory,
        score_candidates=lambda fen, ply: {move.uci(): 0.0 for move in chess.Board(fen).legal_moves},
    )
    assert results[0]["trained"] is True
    assert results[0]["suite_passed"] in {True, False}
    assert (tmp_path / "blitz" / "1000_1300" / "v1.keras").is_file()
