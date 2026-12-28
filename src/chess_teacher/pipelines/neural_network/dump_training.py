"""Turn sampled Lichess dump games into hybrid training rows.

Dump games have moves and ratings, not the stored move-characteristic features.
Pre-move state is rebuilt from the board. Candidate scores are attached later.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import chess

from chess_teacher.pipelines.neural_network.candidate_eval import build_candidate_payload
from chess_teacher.pipelines.neural_network.create_training_set import (
    TrainingDatum,
    TrainingDatumBuilder,
)
from chess_teacher.utils.chess_utils import (
    Color,
    fen_game_phase,
    fen_has_castling_rights,
    fen_has_hanging_piece,
    fen_is_in_check,
    material_balance_white_pov,
)

CandidateScorer = Callable[[str, int], Mapping[str, float]]


def _user_pov(white_pov: float, color: Color) -> float:
    return white_pov if color == Color.WHITE else -white_pov


def _features(board: chess.Board, color: Color, evaluation_white_pov: float | None) -> dict[str, Any]:
    fen = board.fen(en_passant="fen")
    opening, middle, end = fen_game_phase(fen)
    material = material_balance_white_pov(fen)
    user_is_white = color == Color.WHITE
    return {
        "evaluation_before_user_pov": (
            None if evaluation_white_pov is None else _user_pov(evaluation_white_pov, color)
        ),
        "material_balance_before_user_pov": material if user_is_white else -material,
        "is_in_check_before": fen_is_in_check(fen),
        "user_has_hanging_piece_before": fen_has_hanging_piece(board, board.turn),
        "opponent_has_hanging_piece_before": fen_has_hanging_piece(board, not board.turn),
        "has_castling_rights_before": fen_has_castling_rights(board, board.turn),
        "is_opening": opening,
        "is_middle_game": middle,
        "is_end_game": end,
        "opponent_move_was_capture": False,
    }


def _root_eval_white_pov(evals: Mapping[str, float], color: Color) -> float | None:
    if not evals:
        return None
    values = [float(value) for value in evals.values()]
    return max(values) if color == Color.WHITE else min(values)


def datums_from_sampled_game(
    game: Mapping[str, Any],
    *,
    score_candidates: CandidateScorer | None = None,
) -> list[TrainingDatum]:
    """Replay one sampled game and keep the label side's moves."""
    moves = game.get("moves")
    if not isinstance(moves, Sequence) or isinstance(moves, (str, bytes)):
        raise ValueError("sampled game requires a move list")
    label_side = str(game.get("label_side") or "")
    if label_side not in {"white", "black"}:
        raise ValueError(f"sampled game label_side must be white or black, got {label_side!r}")
    color = Color.WHITE if label_side == "white" else Color.BLACK
    game_id = str(game.get("game_id") or game.get("site") or "dump-game")
    account_id = str(game.get("label_player") or label_side)

    board = chess.Board()
    datums: list[TrainingDatum] = []
    previous_opponent: str | None = None
    previous_opponent_capture = False
    move_nr = 0
    for raw_move in moves:
        uci = str(raw_move)
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal dump move {uci!r} in {game_id}")
        mover_is_label = (board.turn == chess.WHITE and color == Color.WHITE) or (
            board.turn == chess.BLACK and color == Color.BLACK
        )
        fen_before = board.fen(en_passant="fen")
        san = board.san(move)
        ply = board.ply()
        captured = board.is_capture(move)
        if mover_is_label:
            move_nr += 1
            identity = TrainingDatumBuilder.derive_move_identity(
                fen_before=fen_before,
                move_uci=uci,
                previous_opponent_move_uci=previous_opponent,
            )
            board_after = board.copy(stack=False)
            board_after.push(move)
            candidate_payload = None
            evaluation = None
            if score_candidates is not None:
                evals = dict(score_candidates(fen_before, ply))
                candidate_payload = build_candidate_payload(evals)
                evaluation = _root_eval_white_pov(evals, color)
            features = _features(board, color, evaluation)
            if previous_opponent:
                features["opponent_move_was_capture"] = previous_opponent_capture
            datums.append(
                TrainingDatum(
                    move_id=f"{game_id}:{ply}",
                    game_id=game_id,
                    account_id=account_id,
                    move_nr=move_nr,
                    ply=ply,
                    color=color,
                    fen_before=fen_before,
                    fen_after=board_after.fen(en_passant="fen"),
                    move_uci=uci,
                    move_san=san,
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
                    candidate_evaluations=candidate_payload,
                )
            )
        else:
            previous_opponent = uci
            previous_opponent_capture = captured
        board.push(move)
    return datums


def datums_from_sampled_games(
    games: Iterable[Mapping[str, Any]],
    *,
    score_candidates: CandidateScorer | None = None,
    max_moves: int | None = None,
) -> list[TrainingDatum]:
    datums: list[TrainingDatum] = []
    for game in games:
        datums.extend(datums_from_sampled_game(game, score_candidates=score_candidates))
        if max_moves is not None and len(datums) >= max_moves:
            return datums[:max_moves]
    return datums
