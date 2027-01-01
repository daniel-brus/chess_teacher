"""Write sampled Lichess dump games into the baseline_dump tables."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from chess_teacher.pipelines.baseline_dump.lichess_dump_sample import SampledGameRecord
from chess_teacher.pipelines.baseline_dump.tables import DumpAccount, DumpRawGame
from chess_teacher.platform.account import AccountPlatform
from chess_teacher.utils.db.client import DatabaseClient

_DUMP_INGESTED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def bucket_username(speed: str, bucket: str) -> str:
    """Stable dump account name, for example ``blitz_1300_1600``."""
    return f"{speed}_{bucket}"


def ensure_dump_account(db_client: DatabaseClient, *, speed: str, bucket: str) -> DumpAccount:
    account = DumpAccount.from_username_and_platform(
        bucket_username(speed, bucket),
        AccountPlatform.LICHESS,
    )
    db_client.ensure_metadata(DumpAccount.get_metadata())
    account.save_to_db(db_client)
    return account


def lichess_record_from_sample(record: SampledGameRecord) -> dict[str, object]:
    """Lichess JSON the existing ingestion loader already knows how to read."""
    return {
        "id": f"{record.game_id}:{record.label_side}",
        "label_side": record.label_side,
        "label_player": record.label_player,
        "rated": True,
        "variant": "standard",
        "speed": record.speed,
        "pgn": record.pgn,
        "createdAt": 1_767_225_600_000,
        "endedAt": 1_767_225_600_000,
        "status": "resign",
        "winner": None,
        "clock": {
            "initial": record.initial_seconds,
            "increment": record.increment_seconds,
        },
        "players": {
            "white": {"user": {"name": record.white}, "rating": record.white_rating},
            "black": {"user": {"name": record.black}, "rating": record.black_rating},
        },
    }


def raw_game_from_sample(record: SampledGameRecord, account: DumpAccount) -> DumpRawGame:
    """Build the Lichess-shaped raw row the existing preprocessor already reads."""
    payload = lichess_record_from_sample(record)
    return DumpRawGame(
        game_id=DumpRawGame.generate_id({
            "account_id": account.account_id,
            "platform_game_id": f"{record.game_id}:{record.label_side}",
        }),
        platform_game_id=f"{record.game_id}:{record.label_side}",
        account_id=account.account_id,
        raw_response=json.dumps(payload),
        source_file="lichess-dump",
        ingested_at=_DUMP_INGESTED_AT,
    )
