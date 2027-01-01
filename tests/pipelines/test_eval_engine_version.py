"""Engine versioning and the real eval worker, driven against a fake UCI engine."""

from __future__ import annotations

import re
import subprocess
import sys
import types
from pathlib import Path

import chess
import pytest
import stockfish.models

from chess_teacher.pipelines.fen_eval_cache import service
from chess_teacher.pipelines.fen_eval_cache.keys import position_key
from chess_teacher.pipelines.fen_eval_cache.service import FenEvalRequest, PositionEvalService
from chess_teacher.pipelines.fen_eval_cache.store import MemoryEvalStore, StoredEval
from chess_teacher.pipelines.neural_network.model.candidate_eval import (
    parse_candidate_evaluations,
)
from chess_teacher.pipelines.neural_network.worker import engine_worker_runners as runners
from chess_teacher.pipelines.neural_network.worker.engine_worker_log import engine_log_sink
from chess_teacher.utils.chess_utils import stockfish as stockfish_module
from chess_teacher.utils.chess_utils.stockfish import STOCKFISH_ENGINE_NAME, StockfishEngine
from chess_teacher.utils.engine_worker import client as client_module
from chess_teacher.utils.engine_worker.errors import EngineBuildMismatchError

_ROOT = Path(__file__).resolve().parents[2]
_VERSION = STOCKFISH_ENGINE_NAME.removeprefix("stockfish-")
_START = chess.STARTING_FEN
_EPD = position_key(_START)

# Scores one centipawn per search depth. A FEN on move 99 crashes the engine.
_FAKE_UCI = """
import sys, time
fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
mode = sys.argv[1]
for raw in sys.stdin:
    cmd = raw.strip()
    if cmd == "uci":
        print("id name Stockfish VERSION\\nuciok")
    elif cmd == "isready":
        print("readyok")
    elif cmd.startswith("position fen"):
        fen = cmd.removeprefix("position fen ")
    elif cmd == "d":
        print(f"Fen: {fen}\\nCheckers:")
    elif cmd.startswith("go"):
        if fen.endswith(" 99"):
            sys.exit(1)
        depth = int(cmd.split()[-1])
        print(f"info depth {depth} score cp {depth} pv e2e4\\nbestmove e2e4")
    elif cmd == "quit":
        if mode == "wedged":
            time.sleep(60)
        break
    sys.stdout.flush()
""".replace("VERSION", _VERSION)

_LAUNCHER = """
import subprocess, sys, types
import stockfish.models
from chess_teacher.pipelines.fen_eval_cache import eval_worker

def popen(_path, **kwargs):
    return subprocess.Popen([sys.executable, sys.argv[1], "ok"], **kwargs)

stockfish.models.subprocess = types.SimpleNamespace(
    Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT
)
eval_worker.main()
"""


@pytest.fixture
def fake_uci(tmp_path: Path) -> Path:
    script = tmp_path / "fake_uci.py"
    script.write_text(_FAKE_UCI, encoding="utf-8")
    return script


def _use_fake_uci(monkeypatch: pytest.MonkeyPatch, script: Path, mode: str = "ok") -> None:
    def popen(_path, **kwargs):
        return subprocess.Popen([sys.executable, str(script), mode], **kwargs)

    fake = types.SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
    monkeypatch.setattr(stockfish.models, "subprocess", fake)


def test_pinned_version_matches_dockerfile() -> None:
    text = (_ROOT / "dockerfile").read_text(encoding="utf-8")
    match = re.search(r"ARG STOCKFISH_TAG=sf_(\S+)", text)
    assert match is not None
    assert f"stockfish-{match.group(1)}" == STOCKFISH_ENGINE_NAME


def test_engine_reports_version_changes_depth_and_quits(monkeypatch, fake_uci) -> None:
    _use_fake_uci(monkeypatch, fake_uci)
    with StockfishEngine(depth=12, path="fake") as engine:
        process = engine._engine._stockfish
        assert engine.engine_name == STOCKFISH_ENGINE_NAME
        assert engine.evaluate_white_pov_pawns(_START) == pytest.approx(0.12)
        engine.set_depth(7)
        assert engine.evaluate_white_pov_pawns(_START) == pytest.approx(0.07)
    assert process.returncode == 0


def test_kill_stops_the_process(monkeypatch, fake_uci) -> None:
    _use_fake_uci(monkeypatch, fake_uci)
    engine = StockfishEngine(path="fake").__enter__()
    process = engine._engine._stockfish
    engine.kill()
    assert process.poll() is not None
    engine.kill()


def test_wedged_engine_is_killed_on_exit(monkeypatch, fake_uci) -> None:
    _use_fake_uci(monkeypatch, fake_uci, "wedged")
    monkeypatch.setattr(stockfish_module, "_QUIT_TIMEOUT_S", 0.2)
    with StockfishEngine(path="fake") as engine:
        process = engine._engine._stockfish
    assert process.poll() not in (None, 0)


def _job(fen: str = _START, depth: int = 12) -> dict:
    return {
        "epd": position_key(fen),
        "fen": fen,
        "ply": 1,
        "eval_depth": depth,
        "candidate_nodes": 0,
    }


@pytest.fixture
def real_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_uci: Path):
    launcher = tmp_path / "launcher.py"
    launcher.write_text(_LAUNCHER, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(_ROOT / "src"))
    monkeypatch.setenv("STOCKFISH_WORKERS", "1")
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(runners, "_EVAL_COMMAND", [sys.executable, str(launcher), str(fake_uci)])
    yield
    runners.evaluate_runner_close()


def test_real_worker_evaluates_and_reports_engine(real_worker) -> None:
    del real_worker
    payload = {"jobs": [_job()], "engine": STOCKFISH_ENGINE_NAME}
    reply = runners.evaluate_runner("evaluate_positions", payload)
    assert reply["engine"] == STOCKFISH_ENGINE_NAME
    assert reply["results"][0]["eval_white_pov"] == pytest.approx(0.12)
    child = runners.evaluate_runner.child
    reply = runners.evaluate_runner("evaluate_positions", {"jobs": [_job(depth=5)]})
    assert reply["results"][0]["eval_white_pov"] == pytest.approx(0.05)
    assert runners.evaluate_runner.child is child


def test_real_worker_refuses_another_engine(real_worker) -> None:
    del real_worker
    with pytest.raises(RuntimeError, match="caller expects stockfish-1;"):
        runners.evaluate_runner("evaluate_positions", {"jobs": [_job()], "engine": "stockfish-1"})


def test_real_worker_failure_names_the_fen(real_worker) -> None:
    del real_worker
    logs: list[str] = []
    token = engine_log_sink.set(logs.append)
    try:
        with pytest.raises(RuntimeError, match="KQkq - 0 99"):
            runners.evaluate_runner(
                "evaluate_positions", {"jobs": [_job(_START.removesuffix("1") + "99")]}
            )
    finally:
        engine_log_sink.reset(token)
    assert any("Eval batch failed" in line for line in logs)


def test_worker_timeout_is_below_client_deadline() -> None:
    assert runners._EVAL_TIMEOUT_S < client_module.EVALUATE_DEADLINE_S


def _service(store: MemoryEvalStore) -> PositionEvalService:
    return PositionEvalService(
        store=store,
        compute_scalar=lambda _fen: 0.5,
        compute_candidates=lambda _fen, _nodes: {"e2e4": 0.5},
    )


def test_rows_from_another_engine_are_recomputed() -> None:
    store = MemoryEvalStore()
    store.upsert_many([StoredEval(_EPD, "stockfish", 9.0, 20, {"old": True}, 100_000)])
    result = _service(store).evaluate(_START, ply=80)
    assert result.eval_white_pov == 0.5
    assert result.candidates["engine"] == STOCKFISH_ENGINE_NAME
    assert store.get_many([_EPD])[_EPD].engine == STOCKFISH_ENGINE_NAME
    parsed = parse_candidate_evaluations(result.candidates)
    assert parsed is not None and parsed["engine"] == STOCKFISH_ENGINE_NAME


@pytest.mark.parametrize("reported", [None, "stockfish-17.1"])
def test_remote_results_from_another_engine_are_refused(monkeypatch, reported) -> None:
    sent: list[dict] = []

    class _Old:
        def run(self, _op: str, payload: dict) -> dict:
            sent.append(payload)
            return {"results": []} if reported is None else {"results": [], "engine": reported}

    monkeypatch.setattr(service, "_remote_eval_enabled", lambda: True)
    monkeypatch.setattr(client_module, "EngineWorkerClient", _Old)
    svc = PositionEvalService(store=MemoryEvalStore())
    with pytest.raises(EngineBuildMismatchError):
        svc.evaluate_many([FenEvalRequest(_START, ply=1)])
    assert sent[0]["engine"] == STOCKFISH_ENGINE_NAME


def test_local_engine_of_another_version_is_labelled_honestly(monkeypatch, fake_uci) -> None:
    _use_fake_uci(monkeypatch, fake_uci)
    monkeypatch.setattr(service, "_remote_eval_enabled", lambda: False)
    store = MemoryEvalStore()
    svc = PositionEvalService(store=store, engine_name="stockfish-99", stockfish_path="fake")
    try:
        svc.evaluate(_START, ply=1, candidate_nodes=0)
        assert svc.engine_name == STOCKFISH_ENGINE_NAME
        assert store.get_many([_EPD])[_EPD].engine == STOCKFISH_ENGINE_NAME
    finally:
        svc.close()
