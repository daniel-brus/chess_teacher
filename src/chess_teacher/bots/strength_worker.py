"""One strength match in a child process. JSON in, JSON out. No Postgres."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from chess_teacher.bots.arena import FinishedGame
from chess_teacher.utils.engine_worker.transfer import download_url


def _game(game: FinishedGame) -> dict[str, object]:
    return {
        "white_id": game.white_id,
        "black_id": game.black_id,
        "opening_id": game.opening_id,
        "result": game.result,
        "reason": game.reason,
        "ply_count": game.ply_count,
        "adjudicated": game.adjudicated,
        "pgn": game.pgn,
    }


def main() -> None:
    message = json.load(sys.stdin)
    spec = str(message["subject_spec"])
    from chess_teacher.bots.arena import rate_subject
    from chess_teacher.bots.stockfish_bot import StockfishBot

    with tempfile.TemporaryDirectory(prefix="engine-strength-") as tmp:
        subject = _subject(spec, message, Path(tmp))
        try:
            match = rate_subject(
                subject,
                spec,
                lambda elo: StockfishBot(elo=int(elo)),
                anchor_elo=int(message["anchor_elo"]),
                n_games=int(message.get("n_games") or 100),
                max_plies=int(message.get("max_plies") or 200),
            )
        finally:
            subject.close()
    json.dump(
        {
            "subject_id": match.subject_id,
            "match_id": match.match_id,
            "games": [_game(game) for game in match.games],
            "fit": {
                "elo": match.fit.elo,
                "stderr": match.fit.stderr,
                "games_used": match.fit.games_used,
                "anchor_set_id": match.fit.anchor_set_id,
            },
        },
        sys.stdout,
    )


def _subject(spec: str, message: dict, root: Path):
    seed = int(message.get("seed") or 0)
    if spec == "random":
        from chess_teacher.bots.random_bot import RandomBot

        return RandomBot(seed=seed)
    if spec.startswith("stockfish:elo:"):
        from chess_teacher.bots.stockfish_bot import StockfishBot

        return StockfishBot(elo=int(spec.removeprefix("stockfish:elo:")))
    weights_url = message.get("weights_url")
    if not isinstance(weights_url, str) or not weights_url:
        raise ValueError(f"No weights URL for {spec}")
    dest = root / "model.keras"
    download_url(weights_url, dest)
    version = spec.split(":")[-1]
    from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot

    return NeuralBaselineBot(
        model_uri=str(dest),
        version=version,
        display_name=f"Personal {version}" if spec.startswith("personal:") else None,
    )


if __name__ == "__main__":
    main()
