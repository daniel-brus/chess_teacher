from __future__ import annotations

from chess_teacher.pipelines.ingestion.raw_games import RawGame
from chess_teacher.pipelines.modes import PipelineMode
from chess_teacher.pipelines.neural_network.data.models import GameSplitAssignment
from chess_teacher.pipelines.neural_network.data.split_steps import AssignGameSplitsStep
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.pipelines.preprocessing.pipeline_steps import (
    EnrichCheapMoveCharacteristicsStep,
    EnrichExpensiveMoveCharacteristicsStep,
    ExtractUserMovesStep,
    RawGamesToGamesStep,
)
from chess_teacher.platform.account import Account
from chess_teacher.utils.pipeline_utils.pipeline_base import Pipeline
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineRunResult, ProgressWindow


def run_preprocessing_pipeline(
    user_id: str,
    account: Account,
    *,
    mode: PipelineMode = PipelineMode.INCREMENTAL,
    progress_window: ProgressWindow | None = None,
    raw_games_class: type[RawGame] = RawGame,
    games_class: type[Game] = Game,
    moves_class: type[Move] = Move,
    characteristics_class: type[MoveCharacteristics] = MoveCharacteristics,
    splits_class: type[GameSplitAssignment] = GameSplitAssignment,
    accounts_class: type[Account] = Account,
    bulk_eval: bool = False,
) -> PipelineRunResult:
    """Build an account-scoped preprocessing pipeline and run it.

    The last step assigns this account's eligible games to the hash split registry.
    """
    pipeline = Pipeline(
        name="preprocessing",
        user_id=user_id,
        account_id=account.account_id,
        steps=[
            RawGamesToGamesStep(
                mode=mode,
                raw_games_class=raw_games_class,
                games_class=games_class,
                accounts_class=accounts_class,
            ),
            ExtractUserMovesStep(
                mode=mode,
                games_class=games_class,
                moves_class=moves_class,
            ),
            EnrichCheapMoveCharacteristicsStep(
                mode=mode,
                moves_class=moves_class,
                characteristics_class=characteristics_class,
            ),
            EnrichExpensiveMoveCharacteristicsStep(
                mode=mode,
                moves_class=moves_class,
                characteristics_class=characteristics_class,
                bulk_eval=bulk_eval,
            ),
            AssignGameSplitsStep(
                games_class=games_class,
                moves_class=moves_class,
                characteristics_class=characteristics_class,
                splits_class=splits_class,
            ),
        ],
        progress_window=progress_window,
    )
    return pipeline.run()
