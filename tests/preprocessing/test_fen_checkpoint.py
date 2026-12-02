"""Checkpoint interval and FEN chunking decide whether a long eval job saves work or drops positions."""

from __future__ import annotations

import pytest

from chess_teacher.pipelines.preprocessing.fen_characteristic import _split_fen_list
from chess_teacher.pipelines.preprocessing.fen_checkpoint import checkpoint_percent_from_env


def test_split_keeps_every_fen_and_does_not_invent_empty_chunks() -> None:
    fens = ["a", "b", "c", "d", "e"]
    chunks = _split_fen_list(fens, 3)
    assert [fen for chunk in chunks for fen in chunk] == fens
    assert all(chunks)
    assert _split_fen_list(fens, 1) == [fens]
    assert _split_fen_list([], 4) == [[]]


def test_checkpoint_percent_honors_a_number_and_turns_off_for_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FEN_EVAL_CHECKPOINT_PERCENT", "25")
    assert checkpoint_percent_from_env("FEN_EVAL_CHECKPOINT_PERCENT") == 25
    monkeypatch.setenv("FEN_EVAL_CHECKPOINT_PERCENT", "0")
    assert checkpoint_percent_from_env("FEN_EVAL_CHECKPOINT_PERCENT") is None
    monkeypatch.setenv("FEN_EVAL_CHECKPOINT_PERCENT", "  ")
    assert checkpoint_percent_from_env("FEN_EVAL_CHECKPOINT_PERCENT") is None


def test_invalid_checkpoint_percent_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FEN_EVAL_CHECKPOINT_PERCENT", "often")
    assert checkpoint_percent_from_env("FEN_EVAL_CHECKPOINT_PERCENT") == 10


def test_unset_checkpoint_percent_disables_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEN_EVAL_CHECKPOINT_PERCENT", raising=False)
    assert checkpoint_percent_from_env("FEN_EVAL_CHECKPOINT_PERCENT") is None
