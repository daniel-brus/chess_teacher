"""Reprocess resets the ingest cursor and deletes the account's storage folders."""

from __future__ import annotations

from unittest.mock import MagicMock

from chess_teacher.backfill.reprocess_api import (
    clear_account_storage_folders,
    reset_account_for_reprocess,
    reset_account_latest_ingestion,
)


class _Store:
    def __init__(self, keys: list[str]) -> None:
        self._keys = keys
        self.deleted: list[str] = []

    def list_keys(self, prefix: str, *, recursive: bool = True) -> list[str]:
        del recursive
        head = prefix.rstrip("/") + "/"
        return [key for key in self._keys if key.startswith(head)]

    def delete_keys(self, keys: list[str]) -> None:
        self.deleted.extend(keys)


def test_reset_clears_the_ingestion_cursor(monkeypatch) -> None:
    account = MagicMock()
    monkeypatch.setattr(
        "chess_teacher.backfill.reprocess_api.Account.fetch_from_db",
        lambda *_args, **_kwargs: account,
    )
    db = MagicMock()
    reset_account_latest_ingestion(db, "acct", logger=MagicMock())
    account.upsert_field.assert_called_once_with(db, "latest_ingestion", None)


def test_clear_deletes_every_folder_that_has_objects() -> None:
    store = _Store(["ingested/acct/a.jsonl", "processed/acct/b.jsonl"])
    clear_account_storage_folders("acct", storage=store, logger=MagicMock())
    assert store.deleted == ["ingested/acct/a.jsonl", "processed/acct/b.jsonl"]


def test_reprocess_resets_the_cursor_and_the_folders(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "chess_teacher.backfill.reprocess_api.reset_account_latest_ingestion",
        lambda *_args, **_kwargs: calls.append("reset"),
    )
    monkeypatch.setattr(
        "chess_teacher.backfill.reprocess_api.clear_account_storage_folders",
        lambda *_args, **_kwargs: calls.append("clear"),
    )
    reset_account_for_reprocess(MagicMock(), "acct", logger=MagicMock())
    assert calls == ["reset", "clear"]
