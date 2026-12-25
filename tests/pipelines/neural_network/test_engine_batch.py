"""The training batch is negotiated from health and survives a JSON round trip."""

from __future__ import annotations

import json

import chess
import numpy as np
import pytest

from chess_teacher.pipelines.neural_network.board_tensor import BOARD_TENSOR_VERSION
from chess_teacher.pipelines.neural_network.create_training_set import (
    TrainingDatum,
    TrainingDatumBuilder,
)
from chess_teacher.pipelines.neural_network.engine_batch import (
    decode_batch,
    encode_batch,
    load_training_batch,
)
from chess_teacher.pipelines.neural_network.engine_contract import (
    SUPPORTED_CONTRACTS,
    choose_contract,
)
from chess_teacher.utils.chess_utils import Color
from chess_teacher.utils.engine_worker.client import EngineWorkerClient
from chess_teacher.utils.engine_worker.errors import EngineBuildMismatchError


def test_advertised_board_contract_matches_the_encoder() -> None:
    assert BOARD_TENSOR_VERSION in SUPPORTED_CONTRACTS["board_tensor"]


def test_missing_contracts_keeps_the_legacy_pickle_path() -> None:
    assert choose_contract(None) is None


def test_choose_contract_uses_the_newest_shared_version() -> None:
    remote = {key: [1, 99] for key in SUPPORTED_CONTRACTS}
    remote["batch"] = [1, 2, 99]
    chosen = choose_contract(remote)
    assert chosen is not None
    assert chosen["batch"] == 2
    assert chosen["state"] == 1


def test_choose_contract_refuses_when_nothing_overlaps() -> None:
    remote = {key: [99] for key in SUPPORTED_CONTRACTS}
    with pytest.raises(EngineBuildMismatchError, match="no shared batch"):
        choose_contract(remote)


def test_json_batch_round_trip_keeps_the_tensors() -> None:
    original = _datum()
    contract = {key: versions[-1] for key, versions in SUPPORTED_CONTRACTS.items()}
    restored = decode_batch(encode_batch([original], contract))
    assert len(restored) == 1
    assert np.array_equal(restored[0].state_vector(), original.state_vector())
    _assert_same_target(restored[0].candidate_style_target(), original.candidate_style_target())


def test_decoder_ignores_unknown_row_fields() -> None:
    original = _datum()
    contract = {key: versions[-1] for key, versions in SUPPORTED_CONTRACTS.items()}
    contract["batch"] = 1
    raw = encode_batch([original], contract).decode("utf-8")
    header, row = raw.splitlines()
    row_obj = json.loads(row)
    row_obj["future_field"] = {"ok": True}
    rebuilt = (header + "\n" + json.dumps(row_obj) + "\n").encode()
    assert decode_batch(rebuilt)[0].move_uci == "e2e4"


def test_gzip_batch_round_trip_and_plain_json_still_loads() -> None:
    original = _datum()
    rows = [original] * 40
    compressed = encode_batch(
        rows,
        {"batch": 2, "state": 1, "board_tensor": BOARD_TENSOR_VERSION, "candidate": 1},
    )
    plain = encode_batch(
        rows,
        {"batch": 1, "state": 1, "board_tensor": BOARD_TENSOR_VERSION, "candidate": 1},
    )
    assert compressed.startswith(b"\x1f\x8b")
    assert not plain.startswith(b"\x1f\x8b")
    assert load_training_batch(compressed)[0].move_uci == "e2e4"
    assert load_training_batch(plain)[0].move_uci == "e2e4"
    assert len(compressed) < len(plain)


def test_decoder_rejects_an_unknown_batch_version() -> None:
    raw = b'{"batch":99,"state":1,"board_tensor":1,"candidate":1}\n'
    with pytest.raises(EngineBuildMismatchError, match="batch=99"):
        decode_batch(raw)


def test_legacy_pickle_still_loads() -> None:
    import pickle

    original = _datum()
    loaded = load_training_batch(pickle.dumps([original], protocol=4))
    assert loaded[0].move_uci == original.move_uci


def test_contract_payload_skips_the_build_check() -> None:
    client = EngineWorkerClient("http://laptop.example", "secret")

    def reject_health(method: str, path: str, **_kwargs: object) -> dict[str, str]:
        if path == "/health":
            raise AssertionError(method)
        return {"job_id": "job-1"}

    client._request = reject_health  # type: ignore[method-assign]
    body = client.submit("fit", {"batch_url": "http://x", "batch_contract": 1})
    assert body["job_id"] == "job-1"


def _assert_same_target(left: object, right: object) -> None:
    assert left is not None and right is not None
    assert isinstance(left, tuple) and isinstance(right, tuple)
    assert len(left) == len(right)
    for left_item, right_item in zip(left, right, strict=True):
        if isinstance(left_item, np.ndarray):
            assert np.array_equal(left_item, right_item)
        else:
            assert left_item == right_item


def _datum() -> TrainingDatum:
    fen = chess.STARTING_FEN
    board = chess.Board(fen)
    move = chess.Move.from_uci("e2e4")
    board.push(move)
    identity = TrainingDatumBuilder.derive_move_identity(fen_before=fen, move_uci="e2e4")
    return TrainingDatum(
        move_id="m1",
        game_id="g1",
        account_id="a1",
        move_nr=1,
        ply=1,
        color=Color.WHITE,
        fen_before=fen,
        fen_after=board.fen(),
        move_uci="e2e4",
        move_san="e4",
        piece_type=identity["piece_type"],
        captured_piece_type=identity["captured_piece_type"],
        promotion_piece_type=identity["promotion_piece_type"],
        from_file=identity["from_file"],
        from_rank=identity["from_rank"],
        to_file=identity["to_file"],
        to_rank=identity["to_rank"],
        delta_file=identity["delta_file"],
        delta_rank=identity["delta_rank"],
        move_distance_chebyshev=identity["move_distance_chebyshev"],
        is_kingside_castle=identity["is_kingside_castle"],
        is_queenside_castle=identity["is_queenside_castle"],
        opponent_piece_type="pawn",
        legal_move_ucis=identity["legal_move_ucis"],
        is_knight_move=identity["is_knight_move"],
        is_bishop_move=identity["is_bishop_move"],
        is_rook_move=identity["is_rook_move"],
        is_queen_move=identity["is_queen_move"],
        is_king_move=identity["is_king_move"],
        is_pawn_move=identity["is_pawn_move"],
        opponent_move_was_pawn=True,
        opponent_move_was_knight=False,
        opponent_move_was_bishop=False,
        opponent_move_was_rook=False,
        opponent_move_was_queen=False,
        opponent_move_was_king=False,
        features={
            "evaluation_before_user_pov": np.float32(0.25),
            "opponent_move_was_capture": False,
        },
        candidate_evaluations={
            "evals_white_pov": {"e2e4": 0.3, "d2d4": 0.1},
            "depth": 12,
            "num_nodes": 1000,
            "method": "stockfish",
        },
    )
