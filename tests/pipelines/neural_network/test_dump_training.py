"""Sampled dump games become hybrid training rows."""

from __future__ import annotations

from chess_teacher.pipelines.neural_network.dump_training import datums_from_sampled_game


def test_label_side_moves_become_datums_with_candidate_scores() -> None:
    game = {
        "game_id": "g1",
        "label_side": "white",
        "label_player": "alice",
        "moves": ["e2e4", "e7e5", "g1f3"],
    }

    def score(fen: str, ply: int) -> dict[str, float]:
        del fen, ply
        return {"e2e4": 0.2, "d2d4": 0.1}

    datums = datums_from_sampled_game(game, score_candidates=score)
    assert [datum.move_uci for datum in datums] == ["e2e4", "g1f3"]
    assert datums[0].account_id == "alice"
    assert datums[0].candidate_evaluations is not None
    assert datums[0].features["is_opening"] is True
    assert datums[1].features["opponent_move_was_capture"] is False
