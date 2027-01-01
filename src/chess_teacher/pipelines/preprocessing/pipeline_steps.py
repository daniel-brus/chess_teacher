from __future__ import annotations

from typing import Any

import polars as pl

from chess_teacher.pipelines.fen_eval_cache.service import (
    bulk_eval_lane,
    close_position_eval_engines,
)
from chess_teacher.pipelines.ingestion.raw_games import RawGame
from chess_teacher.pipelines.modes import (
    PipelineMode,
    ensure_mode_enabled,
    preprocessing_transform_config,
)
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.pipelines.preprocessing.move_characteristics import (
    AttackPressureTransformation,
    CandidateEvaluationsTransformation,
    DiagonalOpennessTransformation,
    HangingValueTransformation,
    KingSafetyTransformation,
    LegalMovesTransformation,
    MaterialBalanceTransformation,
    MeanRankTransformation,
    MoveContextTransformation,
    MoveFlagsTransformation,
    PawnTensionTransformation,
    PinValueTransformation,
    StockfishEvaluationTransformation,
    VerticalOpennessTransformation,
)
from chess_teacher.pipelines.preprocessing.move_extraction import ExtractUserMovesTransformation
from chess_teacher.pipelines.preprocessing.moves import Move, MoveCharacteristics
from chess_teacher.pipelines.preprocessing.opening_tables import RawEcoCode
from chess_teacher.pipelines.preprocessing.transformations import (
    ApplyChessComOpeningLookupTransformation,
    ApplyLichessOpeningNameTransformation,
    CleanPGNTransformation,
    DeriveOpeningTransformation,
    ExpandRawResponseTransformation,
    ExtractGameMetadataTransformation,
    ExtractPlayersAndResultTransformation,
    FilterGamesWithPGNTransformation,
    UseLabeledPlayerTransformation,
)
from chess_teacher.platform.account import Account
from chess_teacher.utils.db.client import DatabaseClient, MergeStrategy
from chess_teacher.utils.exception_utils import PipelineError
from chess_teacher.utils.general_utils import (
    generate_ident_is_literal,
    quote_ident,
    quote_literal,
)
from chess_teacher.utils.pipeline_utils.pipeline_base import PipelineContext
from chess_teacher.utils.pipeline_utils.pipeline_steps import (
    LoadingStrategy,
    TransformStep,
)
from chess_teacher.utils.pipeline_utils.transformations import (
    CreateHashedIdTransformation,
    JoinWithTableTransformation,
    RenameColumnsTransformation,
)

# Cap peak RAM for fat raw_response / PGN frames on small VPS nodes.
_PREPROCESS_GAME_BATCH_SIZE = 500
# Move-level enrich: keyset pages via TransformStep.batch_size (parent already
# implements pagination). Keep well under node RAM when FENs + board metrics
# (or Stockfish MultiPV payloads) are held in-process.
_PREPROCESS_MOVE_BATCH_SIZE = 2000

# PipelineContext.extras key: game_ids ExtractUserMoves just wrote moves for.
# EnrichCheap scopes its anti-join to this set when present (incremental path).
CHEAP_ENRICH_GAME_IDS_EXTRA = "cheap_enrich_game_ids"
# Cap SQL ``IN (...)`` size when scoping EnrichCheap to those games.
_CHEAP_ENRICH_GAME_ID_IN_CHUNK = 500


_PRUNE_CHUNK_SIZE = 1000


def _in_list(keys: list[str]) -> str:
    return ", ".join(quote_literal(key) for key in keys)


class _PruningTransformStep(TransformStep):
    """TransformStep that can delete target rows a full reprocess no longer produces.

    Each batch prunes only rows derived from its own source rows, after saving.
    Rows whose source row is gone are pruned once every batch has succeeded.
    """

    # Column linking target rows to the source row they were derived from.
    _PARENT_KEY = "game_id"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._prune_stale = False
        self._prune_account_id = ""
        self._saved_keys: set[str] = set()
        self._seen_source_rows = False

    def _target_key(self) -> str:
        return self.table_metadata.primary_key[0]

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        if not self._prune_stale:
            super().run(db_client, context)
            return
        if context.account_id is None:
            raise PipelineError(f"[{self.name}] account_id is required to prune stale rows.")
        self._prune_account_id = context.account_id
        self._seen_source_rows = False
        super().run(db_client, context)
        if not self._seen_source_rows:
            self.logger.warning(
                f"[{self.name}] No source rows for account_id={context.account_id}; "
                "skipping stale row cleanup."
            )
            return
        target = self.table_metadata.qualified_name_sql()
        source = self.source_table_metadata.qualified_name_sql()
        parent = quote_ident(self._PARENT_KEY)
        scope = generate_ident_is_literal("account_id", self._prune_account_id)
        deleted = db_client.delete_where(
            self.table_metadata,
            where=(
                f"{scope} AND NOT EXISTS (SELECT 1 FROM {source} AS _parent "
                f"WHERE _parent.{parent} = {target}.{parent})"
            ),
        )
        if deleted:
            self.logger.info(f"[{self.name}] Deleted {deleted} orphaned row(s) from {target}.")

    def _process_loaded_frame(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        df: pl.DataFrame,
    ) -> None:
        if not self._prune_stale or df.height == 0:
            super()._process_loaded_frame(db_client, context, df)
            return
        self._seen_source_rows = True
        self._saved_keys = set()
        parent_keys = [str(key) for key in df[self._PARENT_KEY].unique().to_list()]
        super()._process_loaded_frame(db_client, context, df)

        target = self.table_metadata.qualified_name_sql()
        key = quote_ident(self._target_key())
        parent = quote_ident(self._PARENT_KEY)
        scope = generate_ident_is_literal("account_id", self._prune_account_id)
        stale: list[str] = []
        for start in range(0, len(parent_keys), _PRUNE_CHUNK_SIZE):
            chunk = parent_keys[start : start + _PRUNE_CHUNK_SIZE]
            rows = db_client.engine.execute_parameterized_query(
                f"SELECT {key} FROM {target} WHERE {scope} AND {parent} IN ({_in_list(chunk)});",
                {},
            )
            stale.extend(
                str(row[self._target_key()])
                for row in rows
                if str(row[self._target_key()]) not in self._saved_keys
            )
        deleted = 0
        for start in range(0, len(stale), _PRUNE_CHUNK_SIZE):
            chunk = stale[start : start + _PRUNE_CHUNK_SIZE]
            deleted += db_client.delete_where(
                self.table_metadata, where=f"{scope} AND {key} IN ({_in_list(chunk)})"
            )
        if deleted:
            self.logger.info(f"[{self.name}] Deleted {deleted} stale row(s) from {target}.")

    def _after_save(self, context: PipelineContext, df: pl.DataFrame) -> None:
        del context
        if self._prune_stale:
            self._saved_keys.update(str(key) for key in df[self._target_key()].to_list())


class RawGamesToGamesStep(_PruningTransformStep):
    """Transform raw_games rows into enriched games rows for the current account."""

    def __init__(
        self,
        *,
        mode: PipelineMode = PipelineMode.INCREMENTAL,
        raw_games_class: type[RawGame] = RawGame,
        games_class: type[Game] = Game,
        accounts_class: type[Account] = Account,
    ) -> None:
        on, merge_strategy = preprocessing_transform_config(mode, incremental_on="game_id")
        super().__init__(
            name="RawGamesToGames",
            source_data_class=raw_games_class,
            target_data_class=games_class,
            on=on,
            transformations=[
                ExpandRawResponseTransformation(),
                JoinWithTableTransformation(
                    with_data_class=accounts_class,
                    columns=["account_id", "username", "platform"],
                ),
                FilterGamesWithPGNTransformation(),
                RenameColumnsTransformation({"pgn": "raw_pgn"}),
                ExtractGameMetadataTransformation(),
                ApplyLichessOpeningNameTransformation(),
                UseLabeledPlayerTransformation(),
                ExtractPlayersAndResultTransformation(),
                CleanPGNTransformation(),
                JoinWithTableTransformation(
                    with_data_class=RawEcoCode,
                    left_on=["eco_code"],
                    right_on=["eco_code"],
                    columns=["eco_code_id", "eco_code", "name", "pgn"],
                ),
                DeriveOpeningTransformation(),
                ApplyChessComOpeningLookupTransformation(),
            ],
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=merge_strategy,
            batch_size=_PREPROCESS_GAME_BATCH_SIZE,
        )
        self._prune_stale = mode == PipelineMode.REPROCESS


class ExtractUserMovesStep(_PruningTransformStep):
    """Extract user moves from games into games.moves for the current account."""

    def __init__(
        self,
        *,
        mode: PipelineMode = PipelineMode.INCREMENTAL,
        games_class: type[Game] = Game,
        moves_class: type[Move] = Move,
    ) -> None:
        on, merge_strategy = preprocessing_transform_config(mode, incremental_on="game_id")
        super().__init__(
            name="ExtractUserMoves",
            source_data_class=games_class,
            target_data_class=moves_class,
            on=on,
            source_columns=["game_id", "account_id", "cleaned_pgn", "color", "variant"],
            transformations=[
                ExtractUserMovesTransformation(),
                CreateHashedIdTransformation(data_class=moves_class),
            ],
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=merge_strategy,
            batch_size=_PREPROCESS_GAME_BATCH_SIZE,
        )
        self._prune_stale = mode == PipelineMode.REPROCESS

    def _after_save(self, context: PipelineContext, df: pl.DataFrame) -> None:
        """Stash game_ids that produced moves so EnrichCheap can anti-join only those.

        Games without moves (variants, empty PGNs) are loaded on every run, so
        recording them would hide older gaps from the account-wide fallback.
        """
        super()._after_save(context, df)
        if df.height > 0 and "game_id" in df.columns:
            game_ids = context.extras.setdefault(CHEAP_ENRICH_GAME_IDS_EXTRA, set())
            if not isinstance(game_ids, set):
                game_ids = set(game_ids)
                context.extras[CHEAP_ENRICH_GAME_IDS_EXTRA] = game_ids
            game_ids.update(str(game_id) for game_id in df["game_id"].unique().to_list())
            self.logger.info(
                f"[{self.name}] Recorded {df['game_id'].n_unique()} game_id(s) for "
                f"cheap enrich scope (total={len(game_ids)})."
            )


class EnrichCheapMoveCharacteristicsStep(_PruningTransformStep):
    """Board metrics + move flags into ``move_characteristics`` (no Stockfish).

    Inserts/updates rows so expensive Stockfish steps can checkpoint against
    existing ``move_id``s. Expensive columns stay NULL until the next step.

    Incremental load prefers game_ids stashed by :class:`ExtractUserMovesStep`
    (scoped anti-join). Falls back to account-wide anti-join for catch-up when
    that set is absent (e.g. mc holes without new move extraction) and always
    in retry mode.
    """

    _PARENT_KEY = "move_id"

    _SOURCE_COLUMNS: tuple[str, ...] = (
        "move_id",
        "game_id",
        "account_id",
        "fen_before",
        "fen_after",
        "move_uci",
        "previous_opponent_move_san",
        "previous_opponent_move_uci",
        "opponent_move_was_capture",
    )

    def __init__(
        self,
        *,
        mode: PipelineMode = PipelineMode.INCREMENTAL,
        moves_class: type[Move] = Move,
        characteristics_class: type[MoveCharacteristics] = MoveCharacteristics,
    ) -> None:
        self._mode = mode
        self.moves_class = moves_class
        self.characteristics_class = characteristics_class
        on, merge_strategy = preprocessing_transform_config(mode, incremental_on="move_id")
        super().__init__(
            name="EnrichCheapMoveCharacteristics",
            source_data_class=moves_class,
            target_data_class=characteristics_class,
            on=on,
            source_columns=list(self._SOURCE_COLUMNS),
            transformations=[
                MaterialBalanceTransformation(),
                VerticalOpennessTransformation(),
                DiagonalOpennessTransformation(),
                PawnTensionTransformation(),
                LegalMovesTransformation(),
                KingSafetyTransformation(),
                MeanRankTransformation(),
                AttackPressureTransformation(),
                HangingValueTransformation(),
                PinValueTransformation(),
                MoveContextTransformation(),
                MoveFlagsTransformation(),
            ],
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=merge_strategy,
            batch_size=_PREPROCESS_MOVE_BATCH_SIZE,
        )
        self._prune_stale = mode == PipelineMode.REPROCESS

    def _load_records(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        """Skip anti-join when counts match; else game-scope or account fallback."""
        empty = pl.DataFrame({column: [] for column in self._SOURCE_COLUMNS})
        # Equal counts can hide a gap offset by an orphaned row, so retry always probes.
        is_retry = self._mode == PipelineMode.RETRY
        if (
            self.on is not None
            and not is_retry
            and after_key is None
            and context.account_id is not None
        ):
            moves_meta = self.moves_class.get_metadata()
            mc_meta = self.characteristics_class.get_metadata()
            if db_client.table_exists(moves_meta) and db_client.table_exists(mc_meta):
                scope = generate_ident_is_literal("account_id", context.account_id)
                n_moves = db_client.get_row_count(moves_meta, where=scope)
                n_mc = db_client.get_row_count(mc_meta, where=scope)
                if n_moves == 0 or n_moves == n_mc:
                    self.logger.info(
                        f"[{self.name}] Fast-path skip: moves={n_moves} mc={n_mc} "
                        "(no missing cheap rows)."
                    )
                    return empty

        raw_ids = context.extras.get(CHEAP_ENRICH_GAME_IDS_EXTRA)
        if self.on is not None and not is_retry and raw_ids:
            game_ids = sorted({str(game_id) for game_id in raw_ids})
            if game_ids:
                self.logger.info(
                    f"[{self.name}] Loading missing cheap rows scoped to "
                    f"{len(game_ids)} ExtractUserMoves game_id(s)."
                )
                return self._load_records_for_game_ids(
                    db_client, context, game_ids, after_key=after_key
                )

        return super()._load_records(db_client, context, after_key=after_key)

    def _load_records_for_game_ids(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        game_ids: list[str],
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        """Anti-join moves→mc for a known game_id set (incremental path)."""
        source = self.source_table_metadata.qualified_name_sql()
        if not db_client.table_exists(self.source_table_metadata):
            self.logger.warning(
                f"[{self.name}] Source table {source} does not exist; using empty frame."
            )
            return pl.DataFrame({column: [] for column in self._SOURCE_COLUMNS})

        context.progress_update(f"Reading records from {source} (game-scoped)...")
        moves_sql = self.moves_class.get_metadata().qualified_name_sql()
        mc_sql = self.characteristics_class.get_metadata().qualified_name_sql()
        select_cols = ", ".join(f"m.{quote_ident(col)}" for col in self._SOURCE_COLUMNS)

        # Chunk large IN lists; keyset pagination still uses move_id.
        in_groups = [
            ", ".join(
                quote_literal(game_id)
                for game_id in game_ids[i : i + _CHEAP_ENRICH_GAME_ID_IN_CHUNK]
            )
            for i in range(0, len(game_ids), _CHEAP_ENRICH_GAME_ID_IN_CHUNK)
        ]
        game_pred = " OR ".join(f"m.{quote_ident('game_id')} IN ({group})" for group in in_groups)
        if len(in_groups) > 1:
            game_pred = f"({game_pred})"

        where_parts = [
            game_pred,
            (
                f"NOT EXISTS (SELECT 1 FROM {mc_sql} AS c "
                f"WHERE c.{quote_ident('move_id')} = m.{quote_ident('move_id')})"
            ),
        ]
        source_where = self._context_where_clause(self.source_table_metadata, context)
        if source_where:
            where_parts.append(f"(m.{source_where})")
        if after_key is not None:
            where_parts.append(f"m.{quote_ident('move_id')} > {quote_literal(after_key)}")

        sql = (
            f"SELECT {select_cols}\n"
            f"FROM {moves_sql} AS m\n"
            f"WHERE {' AND '.join(where_parts)}\n"
            f"ORDER BY m.{quote_ident('move_id')}"
        )
        if self.batch_size is not None:
            sql += f"\nLIMIT {int(self.batch_size)}"
        sql += ";"

        rows = db_client.engine.execute_parameterized_query(sql, {})
        if not rows:
            return pl.DataFrame({column: [] for column in self._SOURCE_COLUMNS})
        return pl.DataFrame(rows)


class EnrichExpensiveMoveCharacteristicsStep(TransformStep):
    """Fill Stockfish evaluation + candidate_evaluations on incomplete mc rows.

    Incremental/retry load only rows missing expensive columns. Reprocess
    recomputes expensive columns for all rows in account scope.
    Never uses ``on=move_id`` (that would skip existing incomplete rows).
    Never uses full_sync (would risk deleting cheap-only columns).

    Custom join loader still honors ``TransformStep`` keyset batching via
    ``batch_size`` + ``after_key`` on ``move_id``.
    """

    _LOAD_COLUMNS: tuple[str, ...] = (
        "move_id",
        "game_id",
        "account_id",
        "fen_before",
        "fen_after",
        "move_uci",
        "ply",
    )

    def __init__(
        self,
        *,
        mode: PipelineMode = PipelineMode.INCREMENTAL,
        moves_class: type[Move] = Move,
        characteristics_class: type[MoveCharacteristics] = MoveCharacteristics,
        bulk_eval: bool = False,
    ) -> None:
        ensure_mode_enabled(mode)
        self._mode = mode
        self._bulk_eval = bulk_eval
        self.moves_class = moves_class
        self.characteristics_class = characteristics_class
        # Always upsert: rows already exist from the cheap step; never full_sync.
        super().__init__(
            name="EnrichExpensiveMoveCharacteristics",
            source_data_class=moves_class,
            target_data_class=characteristics_class,
            on=None,
            source_column="move_id",
            source_columns=list(self._LOAD_COLUMNS),
            transformations=[
                StockfishEvaluationTransformation(log_progress_percent=5),
                CandidateEvaluationsTransformation(log_progress_percent=5),
            ],
            loading_strategy=LoadingStrategy.MERGE,
            merge_strategy=MergeStrategy.upsert(),
            batch_size=_PREPROCESS_MOVE_BATCH_SIZE,
        )

    def run(self, db_client: DatabaseClient, context: PipelineContext) -> None:
        try:
            if self._bulk_eval:
                with bulk_eval_lane():
                    super().run(db_client, context)
            else:
                super().run(db_client, context)
        finally:
            # Training often follows in this process and needs the memory.
            close_position_eval_engines()

    def _load_records(
        self,
        db_client: DatabaseClient,
        context: PipelineContext,
        *,
        after_key: str | None = None,
    ) -> pl.DataFrame:
        """Load moves joined to incomplete (or all) move_characteristics rows."""
        moves_meta = self.moves_class.get_metadata()
        mc_meta = self.characteristics_class.get_metadata()
        moves_sql = moves_meta.qualified_name_sql()
        mc_sql = mc_meta.qualified_name_sql()
        empty = pl.DataFrame({column: [] for column in self._LOAD_COLUMNS})

        if not db_client.table_exists(moves_meta) or not db_client.table_exists(mc_meta):
            self.logger.warning(f"[{self.name}] Source tables missing; using empty frame.")
            return empty

        if context.account_id is None:
            if context.user_id is not None:
                raise PipelineError(
                    f"[{self.name}] Cannot scope by user_id alone; account_id is required."
                )
        else:
            account_scope = generate_ident_is_literal("account_id", context.account_id)
            # Empty incomplete probe (partial index) before ordered join+limit.
            if (
                self._mode in (PipelineMode.INCREMENTAL, PipelineMode.RETRY)
                and after_key is None
                and not db_client.exists(
                    mc_meta,
                    f"{account_scope} AND {MoveCharacteristics.sql_expensive_incomplete('')}",
                )
            ):
                self.logger.info(
                    f"[{self.name}] Fast-path skip: no incomplete expensive rows "
                    f"for account_id={context.account_id}."
                )
                return empty

        context.progress_update(f"Reading characteristics rows from {mc_sql}...")
        select_cols = ", ".join(f"m.{quote_ident(col)}" for col in self._LOAD_COLUMNS)
        # Drive from mc so incomplete filters / partial index apply before the join.
        sql = (
            f"SELECT {select_cols}\n"
            f"FROM {mc_sql} AS mc\n"
            f"INNER JOIN {moves_sql} AS m ON m.{quote_ident('move_id')} = mc.{quote_ident('move_id')}"
        )
        clauses: list[str] = []
        if context.account_id is not None:
            clauses.append(f"mc.{generate_ident_is_literal('account_id', context.account_id)}")
        if self._mode in (PipelineMode.INCREMENTAL, PipelineMode.RETRY):
            clauses.append(MoveCharacteristics.sql_expensive_incomplete("mc"))
        if after_key is not None:
            clauses.append(f"mc.{quote_ident('move_id')} > {quote_literal(after_key)}")
        if clauses:
            sql += "\nWHERE " + " AND ".join(f"({c})" for c in clauses)
        sql += f"\nORDER BY mc.{quote_ident('move_id')}"
        if self.batch_size is not None:
            sql += f"\nLIMIT {int(self.batch_size)}"
        sql += ";"

        rows = db_client.engine.execute_parameterized_query(sql, {})
        self.logger.info(
            f"[{self.name}] Loaded {len(rows)} move row(s) for expensive enrichment "
            f"(mode={self._mode.value}, after_key={after_key!r})."
        )
        if not rows:
            return empty
        return pl.DataFrame(rows)
