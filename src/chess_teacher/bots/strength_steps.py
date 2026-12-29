"""Pipeline steps for a bot-strength match against a Stockfish Elo anchor."""

from __future__ import annotations

from dataclasses import dataclass

from chess_teacher.bots.arena import SubjectMatch, rate_subject
from chess_teacher.bots.base import ChessBot
from chess_teacher.bots.presets import parse_personal_preset_key
from chess_teacher.bots.random_bot import RandomBot
from chess_teacher.bots.stockfish_bot import StockfishBot
from chess_teacher.pipelines.neural_network.data.models import (
    BaselineModel,
    PersonalModel,
    StrengthGame,
    StrengthRating,
)
from chess_teacher.pipelines.neural_network.training.mlflow_utils import MLflowTracker
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.general_utils import generate_ident_is_literal, get_current_datetime
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_base import Pipeline, PipelineContext, PipelineStep
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineRunResult, ProgressWindow

logger = get_logger()


@dataclass(frozen=True)
class StrengthRequest:
    """What one strength run should measure.

    ``subject_spec`` is ``random``, ``stockfish:elo:N``, ``baseline:vN``,
    ``personal:{user_id}:{version}``, or ``dump:{speed}:{bucket}``.
    ``anchor_elo`` is the Stockfish ``UCI_Elo`` to start from. A one-sided
    score steps that anchor; it does not discard the games.
    """

    subject_spec: str
    anchor_elo: int
    n_games: int = 100
    max_plies: int = 200
    seed: int = 0


def subject_needs_neural(spec: str) -> bool:
    return spec.startswith("baseline:") or spec.startswith("personal:") or spec.startswith("dump:")


def subject_weights_uri(spec: str, db_client: DatabaseClient) -> str:
    """The stored weights URI. Does not load Keras."""
    if spec.startswith("baseline:"):
        version = spec.removeprefix("baseline:")
        row = BaselineModel.fetch_by_version(db_client, version)
        if row is None or not row.model_uri:
            raise ValueError(f"No weights for {spec}.")
        return row.model_uri
    if spec.startswith("personal:"):
        try:
            user_id, version = parse_personal_preset_key(spec)
        except KeyError as exc:
            raise ValueError(
                f"Unsupported subject {spec!r}. Use personal:{{user_id}}:{{version}}."
            ) from exc
        where = (
            f"{generate_ident_is_literal('user_id', user_id)} AND "
            f"{generate_ident_is_literal('version', version)}"
        )
        personal_rows = PersonalModel.fetch_all_from_db(db_client, where=where, limit=1)
        personal = personal_rows[0] if personal_rows else None
        if personal is None or not personal.model_uri:
            raise ValueError(f"No weights for {spec}.")
        return personal.model_uri
    if spec.startswith("dump:"):
        from chess_teacher.bots.dump_baseline_score import parse_dump_subject
        from chess_teacher.pipelines.baseline_dump.tables import DumpBucketBaseline

        speed, bucket = parse_dump_subject(spec)
        dump_row = DumpBucketBaseline.fetch_latest(db_client, speed=speed, bucket=bucket)
        if dump_row is None or not dump_row.model_uri:
            raise ValueError(f"No weights for {spec}.")
        return dump_row.model_uri
    raise ValueError(f"{spec} has no neural weights")


def _remote_match(request: StrengthRequest, weights_uri: str) -> SubjectMatch:
    from uuid import uuid4

    from chess_teacher.bots.arena import FinishedGame, RatingFit, SubjectMatch
    from chess_teacher.pipelines.neural_network.model.keras_weights import presign_keras_weights_url
    from chess_teacher.pipelines.neural_network.training.mlflow_utils import MLflowTracker
    from chess_teacher.utils.engine_worker.client import PRESIGN_TTL_S, EngineWorkerClient
    from chess_teacher.utils.object_storage.factory import get_raw_storage

    url = presign_keras_weights_url(weights_uri, expires_in=PRESIGN_TTL_S)
    if not url:
        path = MLflowTracker().require_keras_weights(weights_uri)
        storage = get_raw_storage()
        key = f"engine-worker/strength/{uuid4().hex}.keras"
        storage.write_bytes(key, path.read_bytes(), overwrite=True)
        url = storage.presigned_get_url(key, expires_in=PRESIGN_TTL_S)
    if not url:
        raise RuntimeError("storage cannot presign the strength model")
    result = EngineWorkerClient().run(
        "strength_match",
        {
            "subject_spec": request.subject_spec,
            "anchor_elo": request.anchor_elo,
            "n_games": request.n_games,
            "max_plies": request.max_plies,
            "seed": request.seed,
            "weights_url": url,
        },
    )
    if not isinstance(result, dict):
        raise RuntimeError("strength_match returned an invalid body")
    games = tuple(FinishedGame(**game) for game in result["games"])
    fit = RatingFit(**result["fit"])
    return SubjectMatch(
        subject_id=str(result["subject_id"]),
        match_id=str(result["match_id"]),
        games=games,
        fit=fit,
    )


def open_subject(spec: str, db_client: DatabaseClient, *, seed: int) -> ChessBot:
    """Build the bot being rated. Caller closes it."""
    if spec == "random":
        return RandomBot(seed=seed)
    if spec.startswith("stockfish:elo:"):
        return StockfishBot(elo=int(spec.removeprefix("stockfish:elo:")))
    if spec.startswith("baseline:"):
        version = spec.removeprefix("baseline:")
        row = BaselineModel.fetch_by_version(db_client, version)
        if row is None or not row.model_uri:
            raise ValueError(f"No weights for {spec}.")
        from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot

        return NeuralBaselineBot(model_uri=row.model_uri, version=row.version)
    if spec.startswith("personal:"):
        try:
            user_id, version = parse_personal_preset_key(spec)
        except KeyError as exc:
            raise ValueError(
                f"Unsupported subject {spec!r}. Use personal:{{user_id}}:{{version}}."
            ) from exc
        where = (
            f"{generate_ident_is_literal('user_id', user_id)} AND "
            f"{generate_ident_is_literal('version', version)}"
        )
        personal_rows = PersonalModel.fetch_all_from_db(db_client, where=where, limit=1)
        personal = personal_rows[0] if personal_rows else None
        if personal is None or not personal.model_uri:
            raise ValueError(f"No weights for {spec}.")
        from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot

        return NeuralBaselineBot(
            model_uri=personal.model_uri,
            version=personal.version,
            display_name=f"Personal {version}",
        )
    if spec.startswith("dump:"):
        from chess_teacher.bots.dump_baseline_score import parse_dump_subject
        from chess_teacher.pipelines.baseline_dump.tables import DumpBucketBaseline

        speed, bucket = parse_dump_subject(spec)
        dump_row = DumpBucketBaseline.fetch_latest(db_client, speed=speed, bucket=bucket)
        if dump_row is None or not dump_row.model_uri:
            raise ValueError(f"No weights for {spec}.")
        from chess_teacher.bots.neural_baseline_bot import NeuralBaselineBot

        return NeuralBaselineBot(
            model_uri=dump_row.model_uri,
            version=dump_row.version,
            display_name=f"Dump {speed} {bucket} {dump_row.version}",
        )
    raise ValueError(
        f"Unsupported subject {spec!r}. "
        "Use random, stockfish:elo:N, baseline:vN, personal:{user_id}:{version}, "
        "or dump:{speed}:{bucket}."
    )


class ResolveStrengthStep(PipelineStep):
    def __init__(self, request: StrengthRequest) -> None:
        super().__init__(name="ResolveMatchCard")
        self._request = request

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        context.extras["strength_request"] = self._request
        from chess_teacher.utils.engine_worker.client import engine_worker_enabled

        if engine_worker_enabled() and subject_needs_neural(self._request.subject_spec):
            context.extras["strength_remote"] = True
            context.extras["strength_weights_uri"] = subject_weights_uri(
                self._request.subject_spec,
                db_client,
            )
        else:
            context.extras["strength_subject"] = open_subject(
                self._request.subject_spec,
                db_client,
                seed=self._request.seed,
            )
        logger.info(
            "Strength subject=%s anchor=%s games=%s",
            self._request.subject_spec,
            self._request.anchor_elo,
            self._request.n_games,
        )


class PlayStrengthStep(PipelineStep):
    def __init__(self) -> None:
        super().__init__(name="PlayMatches")

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        del db_client
        request: StrengthRequest = context.extras["strength_request"]
        if context.extras.get("strength_remote"):
            context.extras["strength_match"] = _remote_match(
                request,
                str(context.extras["strength_weights_uri"]),
            )
            logger.info(
                "Strength match remote id=%s games=%s elo=%.0f",
                context.extras["strength_match"].match_id,
                context.extras["strength_match"].fit.games_used,
                context.extras["strength_match"].fit.elo,
            )
            return
        subject: ChessBot = context.extras["strength_subject"]
        try:
            match = rate_subject(
                subject,
                request.subject_spec,
                lambda elo: StockfishBot(elo=elo),
                anchor_elo=request.anchor_elo,
                n_games=request.n_games,
                max_plies=request.max_plies,
            )
        finally:
            subject.close()
            context.extras.pop("strength_subject", None)
        context.extras["strength_match"] = match
        logger.info(
            "Strength match id=%s games=%s elo=%.0f stderr=%.0f anchors=%s",
            match.match_id,
            match.fit.games_used,
            match.fit.elo,
            match.fit.stderr,
            match.fit.anchor_set_id,
        )


class FitStrengthStep(PipelineStep):
    """The fit is produced while the games are played. This step only publishes it."""

    def __init__(self) -> None:
        super().__init__(name="FitRatings")

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        del db_client
        match: SubjectMatch = context.extras["strength_match"]
        context.extras["strength_fit"] = match.fit


class RecordStrengthStep(PipelineStep):
    def __init__(self) -> None:
        super().__init__(name="RecordRatings")

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        match: SubjectMatch = context.extras["strength_match"]
        played_at = get_current_datetime()
        for index, game in enumerate(match.games):
            row = StrengthGame(
                id=StrengthGame.generate_id({"match_id": match.match_id, "game_index": index}),
                match_id=match.match_id,
                game_index=index,
                white_id=game.white_id,
                black_id=game.black_id,
                opening_id=game.opening_id,
                result=game.result,
                reason=game.reason,
                ply_count=game.ply_count,
                adjudicated=game.adjudicated,
                pgn=game.pgn,
                played_at=played_at,
            )
            row.save_new_to_db(db_client)
        fit = match.fit
        rating = StrengthRating(
            id=StrengthRating.generate_id({
                "bot_id": match.subject_id,
                "anchor_set_id": fit.anchor_set_id,
                "computed_at": played_at,
            }),
            bot_id=match.subject_id,
            anchor_set_id=fit.anchor_set_id,
            elo=fit.elo,
            stderr=fit.stderr,
            games_used=fit.games_used,
            computed_at=played_at,
        )
        rating.save_new_to_db(db_client)
        context.extras["strength_rating"] = rating
        _log_mlflow(db_client, match.subject_id, fit.elo, fit.stderr)


def _log_mlflow(db_client: DatabaseClient, subject_spec: str, elo: float, stderr: float) -> None:
    if not subject_spec.startswith("baseline:"):
        return
    version = subject_spec.removeprefix("baseline:")
    model = BaselineModel.fetch_by_version(db_client, version)
    if model is None or not model.mlflow_run_id:
        return
    try:
        MLflowTracker().configure()
        import mlflow

        with mlflow.start_run(run_id=model.mlflow_run_id):
            mlflow.log_metric("arena_elo", elo)
            mlflow.log_metric("arena_elo_stderr", stderr)
    except Exception:
        logger.warning(
            "Could not log arena Elo to MLflow run=%s",
            model.mlflow_run_id,
            exc_info=True,
        )


def run_baseline_strength_pipeline(
    request: StrengthRequest,
    *,
    progress_window: ProgressWindow | None = None,
) -> PipelineRunResult:
    """Play ``request`` and store games plus an anchored Elo.

    A swept anchor steps Stockfish ``UCI_Elo`` and keeps the games. The full
    sample is spent only on an anchor the subject does not sweep.
    """
    pipeline = Pipeline(
        name="baseline_strength",
        user_id=None,
        account_id=None,
        steps=[
            ResolveStrengthStep(request),
            PlayStrengthStep(),
            FitStrengthStep(),
            RecordStrengthStep(),
        ],
        progress_window=progress_window,
        lock_timeout_hours=6.0,
    )
    return pipeline.run()
