"""Game statistics are pure frame math. The database load stays out of these tests."""

from datetime import UTC, datetime

import polars as pl

from chess_teacher.analytics.game_statistics import (
    GameFilters,
    apply_filters,
    build_rating_history,
    compute_summary,
    get_dated_bounds,
    load_games_for_accounts,
    sorted_time_controls,
)
from chess_teacher.platform.account import Account, AccountPlatform
from chess_teacher.utils.chess_utils import Color, Result


def _account() -> Account:
    return Account.from_username_and_platform("alice", AccountPlatform.LICHESS)


def _row(
    *,
    when: datetime | None,
    result: str,
    elo: int | None = 1500,
    opponent: int | None = 1400,
    color: str = Color.WHITE.value,
    opening: str | None = "Italian",
    initial: int = 180,
    increment: int = 0,
) -> dict[str, object]:
    account = _account()
    return {
        "game_id": f"{when}-{result}-{color}",
        "account_id": account.account_id,
        "color": color,
        "result": result,
        "variant": "standard",
        "time_control_initial": initial,
        "time_control_increment": increment,
        "start_time": when,
        "opening_family": opening,
        "user_elo": elo,
        "opponent_elo": opponent,
    }


def _games(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def test_empty_account_list_does_not_touch_the_database() -> None:
    assert load_games_for_accounts(None, []).height == 0  # type: ignore[arg-type]


def test_unknown_time_control_sorts_after_the_known_classes() -> None:
    assert sorted_time_controls(["Rapid", "nope", "Bullet"]) == ["Bullet", "Rapid", "nope"]


def test_summary_counts_the_streak_peak_and_opening() -> None:
    account = _account()
    games = _games([
        _row(
            when=datetime(2026, 1, 1, tzinfo=UTC), result=Result.WIN.value, elo=1400, opponent=1600
        ),
        _row(
            when=datetime(2026, 1, 2, tzinfo=UTC), result=Result.WIN.value, elo=1510, opponent=1700
        ),
        _row(
            when=datetime(2026, 1, 3, tzinfo=UTC),
            result=Result.LOSS.value,
            elo=1490,
            color=Color.BLACK.value,
            opening="Sicilian",
        ),
        _row(when=None, result=Result.DRAW.value, elo=None, opponent=None, opening=None),
    ])
    summary = compute_summary(games, {account.account_id: account})

    assert summary.total_games == 4
    assert summary.wins == 2
    assert summary.losses == 1
    assert summary.draws == 1
    assert summary.win_rate_pct == 50.0
    assert summary.longest_win_streak.length == 2
    assert summary.peak_rating is not None
    assert summary.peak_rating.rating == 1510
    assert summary.peak_rating.account_label == "Lichess · alice"
    assert summary.highest_opponent_beat is not None
    assert summary.highest_opponent_beat.opponent_elo == 1700
    assert summary.favorite_time_control is not None
    assert summary.favorite_time_control.time_control == "Blitz"
    assert summary.top_openings[0] == ("Italian", 2)
    assert summary.color_breakdown[Color.WHITE.value].wins == 2
    assert summary.color_breakdown[Color.BLACK.value].losses == 1
    assert get_dated_bounds(games) == (
        datetime(2026, 1, 1, tzinfo=UTC).date(),
        datetime(2026, 1, 3, tzinfo=UTC).date(),
    )


def test_filters_and_rating_history_drop_undated_games() -> None:
    account = _account()
    games = _games([
        _row(when=datetime(2026, 1, 1, tzinfo=UTC), result=Result.WIN.value),
        _row(when=datetime(2026, 2, 1, tzinfo=UTC), result=Result.LOSS.value, initial=600),
    ])
    kept = apply_filters(
        games,
        GameFilters(date_from=datetime(2026, 1, 15).date(), time_controls=frozenset({"Rapid"})),
    )
    assert kept.height == 1
    assert kept["result"][0] == Result.LOSS.value

    history = build_rating_history(games, {account.account_id: account})
    assert history.height == 2
    assert history["series_id"][0].endswith("|Blitz")
    assert "alice" in history["series_label"][0]


def test_filters_keep_only_the_requested_slice() -> None:
    account = _account()
    games = _games([
        _row(when=datetime(2026, 1, 1, tzinfo=UTC), result=Result.WIN.value),
        _row(
            when=datetime(2026, 3, 1, tzinfo=UTC),
            result=Result.LOSS.value,
            color=Color.BLACK.value,
            initial=600,
        ),
    ])
    already_labeled = games.with_columns(pl.lit("Blitz").alias("time_control"))
    kept = apply_filters(
        already_labeled,
        GameFilters(
            colors=frozenset({Color.BLACK.value}),
            results=frozenset({Result.LOSS.value}),
            variants=frozenset({"standard"}),
            account_ids=frozenset({account.account_id}),
            date_to=datetime(2026, 4, 1).date(),
        ),
    )
    assert kept.height == 1
    assert kept["color"][0] == Color.BLACK.value


def test_bounds_are_missing_when_no_game_has_a_date() -> None:
    games = _games([_row(when=None, result=Result.WIN.value)])
    assert get_dated_bounds(games) is None
    summary = compute_summary(games, {})
    assert summary.peak_rating is not None
    assert summary.peak_rating.account_label == "Unknown account"
    assert summary.first_game is None
