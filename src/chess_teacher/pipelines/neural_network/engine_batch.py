"""JSON training batch. The laptop rebuilds tensors from these fields.

Version 1 stores the inputs ``HybridBoardTrainer`` reads. Version 2 is that
same JSON, gzip-compressed, so the laptop downloads fewer bytes. Geometry and
the legal-move list are derived again from ``fen_before`` and ``move_uci``, so a
later release can ignore unknown row fields without a new batch version.
"""

from __future__ import annotations

import gzip
import json
import pickle
from typing import Any

from chess_teacher.pipelines.neural_network.create_training_set import (
    TrainingDatum,
    TrainingDatumBuilder,
)
from chess_teacher.pipelines.neural_network.engine_contract import SUPPORTED_CONTRACTS
from chess_teacher.utils.chess_utils import Color
from chess_teacher.utils.engine_worker.errors import EngineBuildMismatchError

_OPPONENT_FLAGS = (
    "opponent_move_was_pawn",
    "opponent_move_was_knight",
    "opponent_move_was_bishop",
    "opponent_move_was_rook",
    "opponent_move_was_queen",
    "opponent_move_was_king",
)
_HEADER_KEYS = ("batch", "state", "board_tensor", "candidate")


def encode_batch(datums: list[TrainingDatum], contract: dict[str, int]) -> bytes:
    """Serialize ``datums`` for the negotiated contract versions."""
    batch_version = contract.get("batch")
    if batch_version not in {1, 2}:
        raise EngineBuildMismatchError(f"no writer for batch contract {batch_version}")
    header = {key: contract[key] for key in _HEADER_KEYS}
    lines = [json.dumps(header, separators=(",", ":"))]
    lines.extend(
        json.dumps(_row(datum), separators=(",", ":"), ensure_ascii=False) for datum in datums
    )
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    if batch_version == 2:
        return gzip.compress(payload)
    return payload


def load_training_batch(raw: bytes) -> list[TrainingDatum]:
    """Read a JSON batch, or a legacy pickle from a caller that predates the contract."""
    if raw.startswith(b"\x80"):
        loaded = pickle.loads(raw)  # nosec B301  # our own presigned object
        if not isinstance(loaded, list):
            raise ValueError("training pickle was not a list")
        return loaded
    return decode_batch(raw)


def decode_batch(raw: bytes) -> list[TrainingDatum]:
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("training batch is empty")
    header = json.loads(lines[0])
    if not isinstance(header, dict):
        raise ValueError("training batch header must be an object")
    _require_header(header)
    return [_datum(json.loads(line)) for line in lines[1:]]


def _require_header(header: dict[str, Any]) -> None:
    for key in _HEADER_KEYS:
        version = header.get(key)
        if isinstance(version, bool) or not isinstance(version, int):
            raise EngineBuildMismatchError(f"training batch {key} version is missing")
        if version not in SUPPORTED_CONTRACTS[key]:
            raise EngineBuildMismatchError(
                f"training batch {key}={version} is not in {list(SUPPORTED_CONTRACTS[key])}"
            )


def _row(datum: TrainingDatum) -> dict[str, Any]:
    return {
        "move_id": datum.move_id,
        "game_id": datum.game_id,
        "account_id": datum.account_id,
        "move_nr": datum.move_nr,
        "ply": datum.ply,
        "color": str(datum.color),
        "fen_before": datum.fen_before,
        "fen_after": datum.fen_after,
        "move_uci": datum.move_uci,
        "move_san": datum.move_san,
        "opponent_piece_type": datum.opponent_piece_type,
        **{flag: bool(getattr(datum, flag)) for flag in _OPPONENT_FLAGS},
        "features": _plain(datum.features),
        "candidate_evaluations": _plain(datum.candidate_evaluations),
    }


def _datum(row: object) -> TrainingDatum:
    if not isinstance(row, dict):
        raise ValueError("training batch row must be an object")
    fen_before = _text(row, "fen_before")
    move_uci = _text(row, "move_uci")
    identity = TrainingDatumBuilder.derive_move_identity(
        fen_before=fen_before,
        move_uci=move_uci,
    )
    for flag in _OPPONENT_FLAGS:
        identity[flag] = bool(row.get(flag))
    piece = row.get("opponent_piece_type")
    identity["opponent_piece_type"] = piece if isinstance(piece, str) or piece is None else None
    features = row.get("features")
    if not isinstance(features, dict):
        raise ValueError(f"training row {row.get('move_id')!r} features must be an object")
    return TrainingDatum(
        move_id=_text(row, "move_id"),
        game_id=_text(row, "game_id"),
        account_id=str(row.get("account_id") or ""),
        move_nr=int(row.get("move_nr") or 0),
        ply=int(row["ply"]),
        color=Color(str(row.get("color") or "white")),
        fen_before=fen_before,
        fen_after=str(row.get("fen_after") or ""),
        move_uci=move_uci,
        move_san=str(row.get("move_san") or ""),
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
        opponent_piece_type=identity["opponent_piece_type"],
        legal_move_ucis=identity["legal_move_ucis"],
        is_knight_move=identity["is_knight_move"],
        is_bishop_move=identity["is_bishop_move"],
        is_rook_move=identity["is_rook_move"],
        is_queen_move=identity["is_queen_move"],
        is_king_move=identity["is_king_move"],
        is_pawn_move=identity["is_pawn_move"],
        opponent_move_was_pawn=identity["opponent_move_was_pawn"],
        opponent_move_was_knight=identity["opponent_move_was_knight"],
        opponent_move_was_bishop=identity["opponent_move_was_bishop"],
        opponent_move_was_rook=identity["opponent_move_was_rook"],
        opponent_move_was_queen=identity["opponent_move_was_queen"],
        opponent_move_was_king=identity["opponent_move_was_king"],
        features=features,
        candidate_evaluations=row.get("candidate_evaluations")
        if isinstance(row.get("candidate_evaluations"), dict)
        else None,
    )


def _text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"training row {row.get('move_id')!r} requires {key}")
    return value


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        return _plain(item())
    return str(value)
