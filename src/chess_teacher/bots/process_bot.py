"""Parent-side handle for a neural bot running in a child interpreter.

The Streamlit process must not import TensorFlow. The child module name is a
string so importing this file does not load ``play_worker``.
"""

from __future__ import annotations

from typing import Any, Protocol

import chess

from chess_teacher.bots.base import ChessBot
from chess_teacher.bots.move_analysis import BotMoveAnalysis, BotMoveCandidateRow
from chess_teacher.utils.engine_worker.client import engine_worker_enabled
from chess_teacher.utils.engine_worker.errors import (
    EngineWorkerBusyError,
    EngineWorkerUnreachableError,
)
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.step_process import StepProcess, StepProcessError

logger = get_logger()

PLAY_WORKER_MODULE = "chess_teacher.bots.play_worker"


class PlayWorkerProcess(Protocol):
    """The slice of ``StepProcess`` this handle uses. Tests pass a fake."""

    @property
    def running(self) -> bool: ...

    def start(self) -> None: ...

    def call(self, op: str, **payload: Any) -> Any: ...

    def close(self) -> None: ...


class ProcessNeuralBot(ChessBot):
    """One child process for one neural game. ``close`` exits that process."""

    def __init__(
        self,
        *,
        model_uri: str,
        version: str | None = None,
        display_name: str | None = None,
        temperature: float = 0.0,
        process: PlayWorkerProcess | None = None,
    ) -> None:
        self.model_uri = model_uri
        self.version = version
        self.temperature = float(temperature)
        self.name = display_name or (f"Baseline {version}" if version else "NeuralBaseline")
        self.last_move_analysis: BotMoveAnalysis | None = None
        self._closed = False
        self._remote = process is None and engine_worker_enabled()
        self._client: Any = None
        if self._remote:
            from chess_teacher.utils.engine_worker.client import EngineWorkerClient

            self._client = EngineWorkerClient()
            self._process = None
            self._client.health()
            loaded = self._client.load_model({
                "model_url": _https_model_url(model_uri),
                "version": version,
                "display_name": display_name,
                "temperature": self.temperature,
            })
        else:
            self._process = process or StepProcess(PLAY_WORKER_MODULE)
            self._process.start()
            try:
                loaded = self._process.call(
                    "load",
                    model_uri=model_uri,
                    version=version,
                    display_name=display_name,
                    temperature=self.temperature,
                )
            except Exception:
                self.close()
                raise
        if isinstance(loaded, dict):
            name = loaded.get("name")
            if isinstance(name, str) and name:
                self.name = name
        logger.info(
            "Play worker loaded name=%s version=%s",
            self.name,
            version,
        )

    @property
    def running(self) -> bool:
        if self._closed:
            return False
        if self._remote:
            return self._client is not None
        process = self._process
        return process is not None and process.running

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self._closed:
            raise StepProcessError("play worker is not running")
        if self._remote:
            replay = board.copy()
            while replay.move_stack:
                replay.pop()
            try:
                result = self._client.choose_move({
                    "start_fen": replay.fen(),
                    "moves": [move.uci() for move in board.move_stack],
                })
            except EngineWorkerBusyError as exc:
                raise StepProcessError("engine is busy") from exc
            except EngineWorkerUnreachableError as exc:
                raise StepProcessError(
                    "The neural engine is offline. This game cannot switch to another opponent."
                ) from exc
            uci = result.get("uci")
            if not isinstance(uci, str) or not uci:
                raise StepProcessError("choose_move did not return a UCI")
            self.last_move_analysis = _analysis_from_payload(result.get("analysis"))
            return chess.Move.from_uci(uci)
        process = self._process
        if process is None or self._closed:
            raise StepProcessError("play worker is not running")
        result = process.call("choose_move", board=board)
        if not isinstance(result, dict):
            raise StepProcessError("choose_move returned an invalid response")
        uci = result.get("uci")
        if not isinstance(uci, str) or not uci:
            raise StepProcessError("choose_move did not return a UCI")
        analysis = result.get("analysis")
        self.last_move_analysis = analysis if isinstance(analysis, BotMoveAnalysis) else None
        return chess.Move.from_uci(uci)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._remote and self._client is not None:
            try:
                self._client.unload_model()
            except Exception:
                logger.warning("Play unload failed name=%s", self.name, exc_info=True)
            self._client = None
            logger.info("Play worker closed name=%s version=%s", self.name, self.version)
            return
        process = self._process
        self._process = None
        if process is not None:
            process.close()
        logger.info("Play worker closed name=%s version=%s", self.name, self.version)


def _https_model_url(model_uri: str) -> str:
    """Presign the weights so the laptop can download them without storage credentials."""
    if model_uri.startswith("https://") or model_uri.startswith("http://"):
        return model_uri
    from uuid import uuid4

    from chess_teacher.pipelines.neural_network.model.keras_weights import presign_keras_weights_url
    from chess_teacher.pipelines.neural_network.training.mlflow_utils import MLflowTracker
    from chess_teacher.utils.engine_worker.client import PRESIGN_TTL_S
    from chess_teacher.utils.engine_worker.errors import EngineWorkerUnreachableError
    from chess_teacher.utils.object_storage.factory import get_raw_storage

    signed = presign_keras_weights_url(model_uri, expires_in=PRESIGN_TTL_S)
    if signed:
        return signed

    path = MLflowTracker().require_keras_weights(model_uri)
    storage = get_raw_storage()
    key = f"engine-worker/play/{uuid4().hex}.keras"
    storage.write_bytes(key, path.read_bytes(), overwrite=True)
    url = storage.presigned_get_url(key, expires_in=PRESIGN_TTL_S)
    if not url:
        raise EngineWorkerUnreachableError("storage cannot presign the play model")
    return url


def _analysis_from_payload(payload: Any) -> BotMoveAnalysis | None:
    if not isinstance(payload, dict):
        return None
    rows = tuple(
        BotMoveCandidateRow(
            uci=str(row["uci"]),
            san=str(row["san"]),
            model_p=float(row["model_p"]),
            sf_eval_stm=float(row["sf_eval_stm"]),
            delta_vs_best=float(row["delta_vs_best"]),
            is_played=bool(row["is_played"]),
        )
        for row in payload.get("rows") or []
        if isinstance(row, dict)
    )
    return BotMoveAnalysis(
        fen_before=str(payload.get("fen_before") or ""),
        played_uci=str(payload.get("played_uci") or ""),
        played_san=str(payload.get("played_san") or ""),
        rows=rows,
        temperature_used=float(payload.get("temperature_used") or 0.0),
    )
