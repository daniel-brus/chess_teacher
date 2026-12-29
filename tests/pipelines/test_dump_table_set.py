"""Dump table switching and raw-game shaping."""

from __future__ import annotations

from chess_teacher.pipelines.baseline_dump.ingest import bucket_username, raw_game_from_sample
from chess_teacher.pipelines.neural_network.lichess_dump_sample import SampledGameRecord
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.platform.account import Account, AccountPlatform
from chess_teacher.utils.table_set import dump_tables_active, using_dump_tables


def test_live_tables_are_the_default() -> None:
    assert dump_tables_active() is False
    assert Game.get_metadata().schema_name == "games"


def test_dump_tables_switch_and_restore() -> None:
    with using_dump_tables():
        assert Game.get_metadata().schema_name == "baseline_dump"
        assert Account.get_metadata().schema_name == "baseline_dump"
    assert Game.get_metadata().schema_name == "games"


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
    account = Account.from_username_and_platform(
        bucket_username("blitz", "1000_1300"),
        AccountPlatform.LICHESS,
    )
    raw = raw_game_from_sample(record, account)
    assert raw.account_id == account.account_id
    assert '"pgn"' in raw.raw_response
    assert '"initial": 180' in raw.raw_response
