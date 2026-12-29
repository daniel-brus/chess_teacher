"""Assign persistent game splits at the end of preprocessing."""

from __future__ import annotations

from chess_teacher.pipelines.neural_network.data.models import GameSplitAssignment
from chess_teacher.pipelines.neural_network.data.split_registry import SplitRegistry
from chess_teacher.pipelines.neural_network.data.splits import DEFAULT_SPLIT_SALT
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext, PipelineStep

logger = get_logger()


class AssignGameSplitsStep(PipelineStep):
    """Write ``ml.game_split_assignments`` for this account's eligible games.

    Last step of ``run_preprocessing_pipeline``. Same hash policy as
    ``backfill_game_splits.py``. Idempotent. Does **not** change training or
    promotion. New games can lag until the next user-pipeline run (typically ≤1 day).
    """

    def __init__(
        self,
        *,
        split_version: str = DEFAULT_SPLIT_SALT,
        games_class: type[Game] = Game,
        moves_class: type[Move] = Move,
        characteristics_class: type[MoveCharacteristics] = MoveCharacteristics,
        splits_class: type[GameSplitAssignment] = GameSplitAssignment,
    ) -> None:
        super().__init__(name="AssignGameSplits", run_if_earlier_step_failed=True)
        self.split_version = split_version
        self.games_class = games_class
        self.moves_class = moves_class
        self.characteristics_class = characteristics_class
        self.splits_class = splits_class

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        account_id = context.account_id
        if not account_id:
            raise ValueError("AssignGameSplits requires context.account_id")
        registry = SplitRegistry(
            db_client,
            split_version=self.split_version,
            games_class=self.games_class,
            moves_class=self.moves_class,
            characteristics_class=self.characteristics_class,
            splits_class=self.splits_class,
        )
        result = registry.ensure_eligible_games_for_account(account_id)
        context.extras["split_assign"] = result
        logger.info(
            "AssignGameSplits split_version=%s account_id=%s eligible=%s new=%s already=%s",
            result.split_version,
            account_id,
            result.eligible_games,
            result.newly_assigned,
            result.already_assigned,
        )
