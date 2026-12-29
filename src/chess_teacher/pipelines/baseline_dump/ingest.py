"""Write sampled Lichess dump games into the baseline_dump tables."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from chess_teacher.pipelines.ingestion.raw_games import RawGame
from chess_teacher.pipelines.neural_network.lichess_dump_sample import SampledGameRecord
from chess_teacher.platform.account import Account, AccountPlatform
from chess_teacher.utils.db.client import DatabaseClient
from chess_teacher.utils.table_set import using_dump_tables

_DUMP_INGESTED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def bucket_username(speed: str, bucket: str) -> str:
    """Stable dump account name, for example ``blitz_1300_1600``."""
    return f"{speed}_{bucket}"


def ensure_dump_account(db_client: DatabaseClient, *, speed: str, bucket: str) -> Account:
    account = Account.from_username_and_platform(
        bucket_username(speed, bucket),
        AccountPlatform.LICHESS,
    )
    db_client.ensure_metadata(Account.get_metadata())
    account.save_to_db(db_client)
    return account


def raw_game_from_sample(record: SampledGameRecord, account: Account) -> RawGame:
    """Build the Lichess-shaped raw row the existing preprocessor already reads."""
    winner = None
    payload = {
        "id": record.game_id,
        "rated": True,
        "variant": "standard",
        "speed": record.speed,
        "pgn": record.pgn,
        "createdAt": 1_767_225_600_000,
        "endedAt": 1_767_225_600_000,
        "status": "resign",
        "winner": winner,
        "clock": {
            "initial": record.initial_seconds,
            "increment": record.increment_seconds,
        },
        "players": {
            "white": {"user": {"name": record.white}, "rating": record.white_rating},
            "black": {"user": {"name": record.black}, "rating": record.black_rating},
        },
    }
    return RawGame(
        game_id=RawGame.generate_id({
            "account_id": account.account_id,
            "platform_game_id": record.game_id,
        }),
        platform_game_id=record.game_id,
        account_id=account.account_id,
        raw_response=json.dumps(payload),
        source_file="lichess-dump",
        ingested_at=_DUMP_INGESTED_AT,
    )


def write_dump_sample(
    db_client: DatabaseClient,
    records: tuple[SampledGameRecord, ...],
    *,
    speed: str,
    bucket: str,
) -> Account:
    """Create the dump account and raw games. Caller must already be in dump tables."""
    if not records:
        raise ValueError(f"no sampled games for {speed} {bucket}")
    with using_dump_tables():
        account = ensure_dump_account(db_client, speed=speed, bucket=bucket)
        db_client.ensure_metadata(RawGame.get_metadata())
        for record in records:
            raw_game_from_sample(record, account).save_to_db(db_client)
    return account
