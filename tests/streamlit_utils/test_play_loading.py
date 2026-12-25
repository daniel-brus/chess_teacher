from __future__ import annotations

from chess_teacher.bots import stockfish_preset_key
from streamlit_utils.play_loading import (
    MSG_BASELINE_PREPARE,
    MSG_BASELINE_THINKING,
    MSG_OPPONENT_PREPARE,
    MSG_STOCKFISH_ENGINE,
    bot_thinking_message,
    initial_bot_loading_message,
)


def test_initial_bot_loading_message_baseline() -> None:
    assert initial_bot_loading_message("baseline:v1") == MSG_BASELINE_PREPARE


def test_initial_bot_loading_message_stockfish() -> None:
    assert initial_bot_loading_message(stockfish_preset_key(5)) == MSG_STOCKFISH_ENGINE


def test_initial_bot_loading_message_other() -> None:
    assert initial_bot_loading_message("random") == MSG_OPPONENT_PREPARE


def test_bot_thinking_message_baseline() -> None:
    msg = bot_thinking_message("baseline:v1", label="Baseline v1")
    assert "Baseline v1" in msg
    assert MSG_BASELINE_THINKING in msg


def test_bot_thinking_message_personal() -> None:
    msg = bot_thinking_message("personal:user:v1", label="Personal v1")
    assert "Personal v1" in msg
    assert MSG_BASELINE_THINKING in msg


def test_initial_bot_loading_message_personal() -> None:
    from streamlit_utils.play_loading import MSG_PERSONAL_PREPARE

    assert initial_bot_loading_message("personal:user:v1") == MSG_PERSONAL_PREPARE


def test_bot_thinking_message_stockfish() -> None:
    assert bot_thinking_message(stockfish_preset_key(3), label="Stockfish") == (
        "Stockfish is thinking…"
    )


def test_opponent_load_retries_once_after_play_worker_exit(monkeypatch) -> None:
    from chess_teacher.utils.engine_worker.errors import EngineWorkerRejectedError
    from streamlit_utils import play_loading

    calls = {"count": 0}

    def fake_create_bot(*_args, **_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise EngineWorkerRejectedError('{"error": "RuntimeError: play worker exited"}')
        return object()

    monkeypatch.setattr(play_loading, "create_bot", fake_create_bot)
    monkeypatch.setattr(play_loading.time, "sleep", lambda _seconds: None)
    retries: list[str] = []
    bot = play_loading._create_bot_with_retry(
        "personal:user:v1",
        baseline_temperature=0.0,
        db_client=None,  # type: ignore[arg-type]
        user_id="user",
        on_progress=None,
        on_retry=lambda: retries.append("retry"),
    )
    assert bot is not None
    assert calls["count"] == 2
    assert retries == ["retry"]
