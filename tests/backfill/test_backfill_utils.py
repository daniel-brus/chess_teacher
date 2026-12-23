"""Backfill moves storage objects and clears game rows. The database and bucket are fakes."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from chess_teacher.backfill.backfill_utils import (
    _where_account_ids,
    clear_user_game_tables,
    move_processed_and_failed_to_ingested,
    move_processed_and_failed_to_ingested_for_all_accounts,
)
from chess_teacher.utils.exception_utils import FileError


class _Store:
    def __init__(self, keys: dict[str, bytes | None] | None = None) -> None:
        self.keys = dict(keys or {})
        self.moves: list[tuple[str, str]] = []

    def list_keys(self, prefix: str, *, recursive: bool = True) -> list[str]:
        del recursive
        return [key for key in self.keys if key.startswith(prefix.rstrip("/") + "/")]

    def read_bytes(self, key: str) -> bytes | None:
        return self.keys.get(key)

    def exists(self, key: str) -> bool:
        return key in self.keys

    def move_verified(self, source_key: str, dest_key: str, *, overwrite: bool = False) -> None:
        del overwrite
        self.moves.append((source_key, dest_key))
        self.keys[dest_key] = self.keys.pop(source_key)


def test_where_clause_is_false_when_there_are_no_accounts() -> None:
    assert _where_account_ids([]) == "FALSE"
    assert "IN (" in _where_account_ids(["a", "b"])


def test_move_skips_empty_prefixes_and_keeps_a_colliding_object() -> None:
    store = _Store({
        "processed/acct/games.jsonl": b"new",
        "ingested/acct/games.jsonl": b"old",
    })
    move_processed_and_failed_to_ingested("acct", storage=store, logger=MagicMock())
    assert len(store.moves) == 1
    source, dest = store.moves[0]
    assert source == "processed/acct/games.jsonl"
    assert dest != "ingested/acct/games.jsonl"
    assert dest.startswith("ingested/acct/games_")


def test_overwrite_replaces_the_ingested_object() -> None:
    store = _Store({"failed/acct/a.jsonl": b"x", "ingested/acct/a.jsonl": b"old"})
    move_processed_and_failed_to_ingested(
        "acct",
        overwrite=True,
        storage=store,
        logger=MagicMock(),
    )
    assert store.moves == [("failed/acct/a.jsonl", "ingested/acct/a.jsonl")]


def test_a_failed_move_names_both_keys() -> None:
    class _Broken(_Store):
        def move_verified(self, source_key: str, dest_key: str, *, overwrite: bool = False) -> None:
            del overwrite
            raise FileError("disk")

    store = _Broken({"processed/acct/a.jsonl": b"x"})
    with pytest.raises(FileError, match=r"processed/acct/a.jsonl -> ingested/acct/a.jsonl"):
        move_processed_and_failed_to_ingested("acct", storage=store, logger=MagicMock())


def test_every_account_is_visited(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def move(account_id: str, **_kwargs: object) -> None:
        seen.append(account_id)

    monkeypatch.setattr(
        "chess_teacher.backfill.backfill_utils.move_processed_and_failed_to_ingested",
        move,
    )
    monkeypatch.setattr(
        "chess_teacher.backfill.backfill_utils.Account.fetch_all_from_db",
        lambda _db: [MagicMock(account_id="a"), MagicMock(account_id="b")],
    )
    move_processed_and_failed_to_ingested_for_all_accounts(MagicMock(), logger=MagicMock())
    assert seen == ["a", "b"]


def test_clear_does_nothing_when_the_user_has_no_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    user = MagicMock()
    user.get_linked_accounts.return_value = []
    monkeypatch.setattr(
        "chess_teacher.backfill.backfill_utils.User.fetch_from_db",
        lambda *_args, **_kwargs: user,
    )
    db = MagicMock()
    clear_user_game_tables(db, "user-1", logger=MagicMock())
    db.delete_where.assert_not_called()


def test_clear_deletes_moves_games_and_raw_games(monkeypatch: pytest.MonkeyPatch) -> None:
    user = MagicMock()
    user.get_linked_accounts.return_value = [MagicMock(account_id="acct")]
    monkeypatch.setattr(
        "chess_teacher.backfill.backfill_utils.User.fetch_from_db",
        lambda *_args, **_kwargs: user,
    )
    db = MagicMock()
    db.delete_where.return_value = 2
    clear_user_game_tables(db, "user-1", logger=MagicMock())
    assert db.delete_where.call_count == 3
    assert db.ensure_metadata.call_count == 3
