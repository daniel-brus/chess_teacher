"""Dump row classes reuse the live definitions and only change metadata."""

from __future__ import annotations

from chess_teacher.pipelines.baseline_dump.ingest import (
    bucket_username,
    lichess_record_from_sample,
    raw_game_from_sample,
)
from chess_teacher.pipelines.baseline_dump.lichess_dump_sample import SampledGameRecord
from chess_teacher.pipelines.baseline_dump.tables import DumpAccount, DumpGame, DumpRawGame
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.platform.account import AccountPlatform


def test_live_game_metadata_stays_on_the_live_table() -> None:
    assert Game.get_metadata().schema_name == "games"
    assert DumpGame.get_metadata().schema_name == "baseline_dump"
    assert issubclass(DumpGame, Game)
    assert DumpGame.get_metadata().column_names() == Game.get_metadata().column_names()


def test_sampled_game_becomes_a_lichess_raw_row() -> None:
    record = SampledGameRecord(
        game_id="abcd1234",
        site="https://lichess.org/abcd1234",
        speed="blitz",
        white="alice",
        black="bob",
        white_rating=1500,
        black_rating=1480,
        white_rating_converted=1100,
        black_rating_converted=1090,
        moves_uci=("e2e4",),
        moves_san=("e4",),
        label_side="white",
        label_player="alice",
        pgn='[Event "Rated Blitz game"]\n\n1. e4 *\n',
        initial_seconds=180,
        increment_seconds=0,
    )
    account = DumpAccount.from_username_and_platform(
        bucket_username("blitz", "1000_1300"),
        AccountPlatform.LICHESS,
    )
    raw = raw_game_from_sample(record, account)
    payload = lichess_record_from_sample(record)
    assert isinstance(raw, DumpRawGame)
    assert raw.account_id == account.account_id
    assert payload["id"] == "abcd1234:white"
    assert payload["label_side"] == "white"
    assert payload["label_player"] == "alice"
    assert raw.platform_game_id == "abcd1234:white"
    assert '"pgn"' in raw.raw_response
    assert '"initial": 180' in raw.raw_response
