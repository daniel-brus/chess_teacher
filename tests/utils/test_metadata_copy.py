"""Copied table metadata keeps the source shape under a new schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.utils.exception_utils import MetadataError
from chess_teacher.utils.metadata_utils import TableMetadata

_DUMP = (
    Path(__file__).resolve().parents[2] / "src/chess_teacher/pipelines/baseline_dump/metadata.yml"
)


def test_dump_games_copy_live_columns_into_baseline_dump_schema() -> None:
    live = Game.get_metadata()
    copied = TableMetadata(key="games", yaml_path=_DUMP)
    assert copied.schema_name == "baseline_dump"
    assert copied.table_name == "games"
    assert copied.column_names() == live.column_names()
    assert copied.primary_key == live.primary_key
    assert copied.qualified_name_sql() != live.qualified_name_sql()


def test_metadata_copy_cycle_is_rejected(tmp_path: Path) -> None:
    first = tmp_path / "first.yml"
    second = tmp_path / "second.yml"
    first.write_text(
        """
tables:
  games:
    schema: one
    table: games
    copy_from:
      path: second.yml
      key: games
""",
        encoding="utf-8",
    )
    second.write_text(
        """
tables:
  games:
    schema: two
    table: games
    copy_from:
      path: first.yml
      key: games
""",
        encoding="utf-8",
    )
    with pytest.raises(MetadataError, match="cycle"):
        TableMetadata(key="games", yaml_path=first)


def test_copied_table_cannot_redefine_columns(tmp_path: Path) -> None:
    source = tmp_path / "source.yml"
    source.write_text(
        """
tables:
  games:
    schema: games
    table: games
    columns:
      - name: game_id
        data_type: text
        nullable: false
""",
        encoding="utf-8",
    )
    copied = tmp_path / "copy.yml"
    copied.write_text(
        """
tables:
  games:
    schema: baseline_dump
    table: games
    copy_from:
      path: source.yml
      key: games
    columns:
      - name: game_id
        data_type: text
""",
        encoding="utf-8",
    )
    with pytest.raises(MetadataError, match="must not redefine"):
        TableMetadata(key="games", yaml_path=copied)


def test_metadata_yaml_is_parsed_once(tmp_path: Path) -> None:
    path = tmp_path / "cached.yml"
    path.write_text(
        """
tables:
  games:
    schema: one
    table: games
    columns:
      - name: id
        data_type: text
        nullable: false
""",
        encoding="utf-8",
    )
    first = TableMetadata(key="games", yaml_path=path)
    path.unlink()
    second = TableMetadata(key="games", yaml_path=str(path))
    assert second == first
    assert second is not first
