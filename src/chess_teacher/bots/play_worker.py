"""Child interpreter for one neural play game.

Stdout is the pickle protocol. Logging goes to stderr. Exiting this process
is what returns the Keras allocation to the host.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess

_PARENT_POLL_SEC = 1.0


def _parent_process_gone(parent_pid: int) -> bool:
    """True when this process has been reparented.

    A parent pid of 1 is a live parent when Streamlit is PID 1 in the pod.
    """
    return os.getppid() != parent_pid


def _watch_parent_process(
    parent_pid: int,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """SIGKILL this process after the parent process exits.

    ``prctl(PR_SET_PDEATHSIG)`` fires when the creating thread exits, not when
    the parent process exits. Streamlit runs the script on a thread that ends
    after each rerun, so that signal killed the worker between moves.

    SIGTERM is not enough. Importing the package installs a SIGTERM handler
    that only flushes logs. SIGKILL cannot be caught.
    """
    while not _parent_process_gone(parent_pid):
        sleep(_PARENT_POLL_SEC)
    os.kill(os.getpid(), signal.SIGKILL)


def _arm_parent_death() -> None:
    """Start the parent-process watch from this process."""
    parent = os.getppid()
    threading.Thread(
        target=_watch_parent_process,
        args=(parent,),
        name="play-worker-parent",
        daemon=True,
    ).start()


class PlayWorker:
    """Holds the in-process bot for the ``load`` and ``choose_move`` ops."""

    def __init__(self, *, bot_factory: Any | None = None) -> None:
        self._bot: Any | None = None
        self._bot_factory = bot_factory

    def load(
        self,
        *,
        model_uri: str,
        version: str | None = None,
        display_name: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, str]:
        if self._bot_factory is not None:
            bot = self._bot_factory(
                model_uri=model_uri,
                version=version,
                display_name=display_name,
                temperature=temperature,
            )
        else:
            from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot

            bot = NeuralBaselineBot(
                model_uri=model_uri,
                version=version,
                display_name=display_name,
                temperature=temperature,
            )
        self._bot = bot
        name = getattr(bot, "name", None)
        return {"name": name if isinstance(name, str) and name else "NeuralBaseline"}

    def choose_move(self, *, board: chess.Board) -> dict[str, Any]:
        bot = self._bot
        if bot is None:
            raise RuntimeError("choose_move requires load")
        move = bot.choose_move(board)
        return {"uci": move.uci(), "analysis": bot.last_move_analysis}

    def close(self) -> None:
        bot = self._bot
        self._bot = None
        if bot is not None:
            bot.close()


def _analysis_dict(analysis: Any) -> dict[str, Any] | None:
    if analysis is None:
        return None
    return {
        "fen_before": analysis.fen_before,
        "played_uci": analysis.played_uci,
        "played_san": analysis.played_san,
        "temperature_used": analysis.temperature_used,
        "rows": [
            {
                "uci": row.uci,
                "san": row.san,
                "model_p": row.model_p,
                "sf_eval_stm": row.sf_eval_stm,
                "delta_vs_best": row.delta_vs_best,
                "is_played": row.is_played,
            }
            for row in analysis.rows
        ],
    }


def _serve_json() -> None:
    """One JSON object per line. Stdout is the protocol. Logs stay on stderr."""
    from chess_teacher.utils.engine_worker.transfer import download_url

    worker = PlayWorker()
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            message = json.loads(line)
            op = str(message.get("op") or "")
            payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}
            try:
                if op == "shutdown":
                    _reply(True, {})
                    return
                result = _json_op(worker, op, payload, download_url)
                _reply(True, result)
            except Exception as exc:
                _reply(False, error=f"{type(exc).__name__}: {exc}")
    finally:
        worker.close()


def _json_op(
    worker: PlayWorker, op: str, payload: dict[str, Any], download_url: Any
) -> dict[str, Any]:
    if op == "load_model":
        persistent = Path(tempfile.mkdtemp(prefix="engine-play-model-")) / "model.keras"
        download_url(str(payload["model_url"]), persistent)
        return worker.load(
            model_uri=str(persistent),
            version=payload.get("version"),
            display_name=payload.get("display_name"),
            temperature=float(payload.get("temperature") or 0.0),
        )
    if op == "choose_move":
        board = chess.Board(str(payload["start_fen"]))
        for uci in payload.get("moves") or []:
            board.push_uci(str(uci))
        chosen = worker.choose_move(board=board)
        return {"uci": chosen["uci"], "analysis": _analysis_dict(chosen.get("analysis"))}
    if op == "unload_model":
        worker.close()
        return {}
    raise ValueError(f"unknown play op {op}")


def _reply(ok: bool, result: dict[str, Any] | None = None, *, error: str | None = None) -> None:
    sys.stdout.write(json.dumps({"ok": ok, "result": result, "error": error}) + "\n")
    sys.stdout.flush()


def main() -> None:
    """Serve load and choose_move until the parent asks the process to exit."""
    if "--json" in sys.argv:
        _serve_json()
        return
    _arm_parent_death()
    protocol_out = sys.stdout.buffer
    sys.stdout = sys.stderr
    from chess_teacher.utils.pipeline_utils.step_process import serve

    worker = PlayWorker()
    try:
        serve(
            {"load": worker.load, "choose_move": worker.choose_move},
            protocol_out,
        )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
