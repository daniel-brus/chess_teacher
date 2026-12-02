"""SQL ident helpers and path keys. These are easy to get wrong and hard to see."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from chess_teacher.utils.general_utils import (
    as_utc,
    assert_valid_timezone,
    build_daily_key,
    build_daily_path,
    build_day_hour_minute_path,
    generate_hash,
    generate_ident_eq_literal,
    generate_ident_is_literal,
    generate_idents_are_literals,
    get_current_datetime,
    load_yaml,
    quote_literal,
    require_ident,
)


def test_hash_joins_a_list_before_hashing() -> None:
    assert generate_hash(["a", "b"]) == generate_hash("a,b")
    assert generate_hash("a") != generate_hash("b")


def test_daily_key_appends_utc_date_and_optional_file() -> None:
    today = datetime.now(UTC).strftime("%Y/%m/%d")
    assert build_daily_key("ingested/account") == f"ingested/account/{today}"
    assert build_daily_key("ingested/account", "games.jsonl") == (
        f"ingested/account/{today}/games.jsonl"
    )


def test_daily_paths_create_the_directory(tmp_path: Path) -> None:
    today = datetime.now(UTC).strftime("%Y/%m/%d")
    directory = build_daily_path(tmp_path)
    assert directory == tmp_path / today
    assert directory.is_dir()
    written = build_daily_path(tmp_path, "games.jsonl")
    assert written == directory / "games.jsonl"
    stamped = build_day_hour_minute_path(tmp_path, "app.log")
    assert stamped.name == "app.log"
    assert stamped.parent.is_dir()


def test_load_yaml_rejects_the_wrong_shape(tmp_path: Path) -> None:
    text = tmp_path / "notes.txt"
    text.write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid file type"):
        load_yaml(text)

    listing = tmp_path / "list.yml"
    listing.write_text("- one\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_yaml(listing)

    mapping = tmp_path / "ok.yaml"
    mapping.write_text("a: 1\n", encoding="utf-8")
    assert load_yaml(mapping) == {"a": 1}


def test_current_time_is_aware_and_naive_values_become_utc() -> None:
    now = get_current_datetime()
    assert now.tzinfo is not None
    naive = datetime(2026, 1, 1, 12, 0)
    assert as_utc(naive).tzinfo is UTC
    assert as_utc(naive.replace(tzinfo=UTC)) == naive.replace(tzinfo=UTC)


def test_timezone_must_be_a_real_zone() -> None:
    assert_valid_timezone("UTC")
    with pytest.raises(ValueError, match="Invalid timezone"):
        assert_valid_timezone("Not/AZone")


def test_sql_helpers_quote_and_null() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        require_ident("  ", what="column")
    with pytest.raises(ValueError, match="Invalid column"):
        require_ident("1bad", what="column")

    assert quote_literal(None) == "NULL"
    assert quote_literal(3) == "'3'"
    assert quote_literal("a'b") == "'a''b'"
    assert generate_ident_is_literal("version", None) == '"version" IS NULL'
    assert generate_ident_eq_literal("version", None) == '"version" = NULL'
    assert generate_idents_are_literals(["user_id"], ["abc"]) == "\"user_id\" = 'abc'"
    with pytest.raises(ValueError, match="must be the same"):
        generate_idents_are_literals(["a", "b"], ["only"])
