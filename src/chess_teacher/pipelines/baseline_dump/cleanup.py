"""Remove one bucket's training data once its model is trained."""

from __future__ import annotations

from chess_teacher.pipelines.baseline_dump.tables import (
    DumpGame,
    DumpGameSplitAssignment,
    DumpMove,
    DumpMoveCharacteristics,
    DumpRawGame,
)
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.general_utils import generate_ident_is_literal
from chess_teacher.utils.logging import get_logger
from chess_teacher.utils.metadata_utils import TableMetadata
from chess_teacher.utils.object_storage.base import ObjectStorage
from chess_teacher.utils.object_storage.factory import get_raw_storage

logger = get_logger()

_DUMP_SCHEMA = "baseline_dump"
_STORAGE_FOLDERS = ("ingested", "failed", "processed")
# Games go last: the split rows are found through them, so a rerun can finish.
_ACCOUNT_TABLES = (DumpMoveCharacteristics, DumpMove, DumpRawGame, DumpGame)


def _dump_table(metadata: TableMetadata) -> TableMetadata:
    if metadata.schema_name != _DUMP_SCHEMA:
        raise ValueError(f"refusing to clean {metadata.qualified_name_sql()}")
    return metadata


def cleanup_dump_bucket(
    db_client: DatabaseClient,
    account_id: str,
    *,
    storage: ObjectStorage | None = None,
) -> None:
    """Delete this account's games, moves, splits and sample files. Models stay."""
    if not account_id:
        raise ValueError("account_id is required")
    where = generate_ident_is_literal("account_id", account_id)
    games = _dump_table(DumpGame.get_metadata())
    splits = _dump_table(DumpGameSplitAssignment.get_metadata())
    tables = [_dump_table(cls.get_metadata()) for cls in _ACCOUNT_TABLES]
    present = [table for table in tables if db_client.table_exists(table)]

    emptied: list[TableMetadata] = []
    if games in present and db_client.table_exists(splits):
        _delete(
            db_client,
            splits,
            f'"game_id" IN (SELECT "game_id" FROM {games.qualified_name_sql()} WHERE {where})',
        )
        emptied.append(splits)
    for table in present:
        _delete(db_client, table, where)
        emptied.append(table)
    for table in emptied:
        _reclaim_if_empty(db_client, table)

    store = storage if storage is not None else get_raw_storage()
    for folder in _STORAGE_FOLDERS:
        keys = store.list_keys(ObjectStorage.resolve_key(folder, account_id))
        if keys:
            store.delete_keys(keys, missing_ok=True)
            logger.info("Dump cleanup removed %s %s file(s)", len(keys), folder)


def _delete(db_client: DatabaseClient, table: TableMetadata, where: str) -> None:
    deleted = db_client.delete_where(table, where)
    logger.info("Dump cleanup deleted %s row(s) from %s", deleted, table.qualified_name_sql())


def _reclaim_if_empty(db_client: DatabaseClient, table: TableMetadata) -> None:
    """Give the disk back now. DELETE alone leaves the space with the table."""
    name = table.qualified_name_sql()
    db_client.engine.execute_statements([
        f"DO $$ BEGIN LOCK TABLE {name} IN ACCESS EXCLUSIVE MODE; "
        f"IF NOT EXISTS (SELECT 1 FROM {name}) THEN TRUNCATE TABLE {name}; END IF; END $$"
    ])
