"""Rating buckets, Lichess speed mapping, and Chess.com conversion."""

from __future__ import annotations

import pytest

from chess_teacher.pipelines.neural_network.rating_bands import (
    LICHESS_BLITZ_TO_CHESS_COM,
    LICHESS_RAPID_TO_CHESS_COM,
    BaselineSpeed,
    GameSpeed,
    RatingBucket,
    RatingPlatform,
    baseline_speed_for,
    bucket_for_rating,
    convert_lichess_rating,
    estimated_duration_seconds,
    interpolate_rating_table,
    lichess_speed,
    rating_bucket,
    to_chess_com_rating,
)


@pytest.mark.parametrize(
    ("rating", "bucket"),
    [
        (0, RatingBucket.UNDER_700),
        (699, RatingBucket.UNDER_700),
        (699.9, RatingBucket.UNDER_700),
        (700, RatingBucket.RATING_700_1000),
        (999, RatingBucket.RATING_700_1000),
        (999.9, RatingBucket.RATING_700_1000),
        (1000, RatingBucket.RATING_1000_1300),
        (1299, RatingBucket.RATING_1000_1300),
        (1300, RatingBucket.RATING_1300_1600),
        (1599, RatingBucket.RATING_1300_1600),
        (1600, RatingBucket.RATING_1600_1900),
        (1899, RatingBucket.RATING_1600_1900),
        (1900, RatingBucket.RATING_1900_2200),
        (2199, RatingBucket.RATING_1900_2200),
        (2199.9, RatingBucket.RATING_1900_2200),
        (2200, RatingBucket.OVER_2200),
        (2500, RatingBucket.OVER_2200),
    ],
)
def test_rating_bucket_edges(rating: float, bucket: RatingBucket) -> None:
    assert rating_bucket(rating) is bucket


@pytest.mark.parametrize(
    ("speed", "baseline"),
    [
        (GameSpeed.ULTRA_BULLET, BaselineSpeed.BLITZ),
        (GameSpeed.BULLET, BaselineSpeed.BLITZ),
        (GameSpeed.BLITZ, BaselineSpeed.BLITZ),
        (GameSpeed.RAPID, BaselineSpeed.RAPID),
        (GameSpeed.CLASSICAL, BaselineSpeed.RAPID),
        ("ultraBullet", BaselineSpeed.BLITZ),
        ("bullet", BaselineSpeed.BLITZ),
        ("classical", BaselineSpeed.RAPID),
    ],
)
def test_baseline_speed_mapping(speed: GameSpeed | str, baseline: BaselineSpeed) -> None:
    assert baseline_speed_for(speed) is baseline


def test_unknown_speed_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown game speed"):
        baseline_speed_for("correspondence")


@pytest.mark.parametrize(
    ("initial", "increment", "speed"),
    [
        (15, 0, GameSpeed.ULTRA_BULLET),
        (0, 0, GameSpeed.ULTRA_BULLET),
        (30, 0, GameSpeed.BULLET),
        (60, 0, GameSpeed.BULLET),
        (179, 0, GameSpeed.BULLET),
        (180, 0, GameSpeed.BLITZ),
        (300, 0, GameSpeed.BLITZ),
        (180, 2, GameSpeed.BLITZ),  # 180 + 80 = 260
        (479, 0, GameSpeed.BLITZ),
        (480, 0, GameSpeed.RAPID),  # Lichess rapid; app 600s cutoff would still say blitz
        (600, 0, GameSpeed.RAPID),
        (1499, 0, GameSpeed.RAPID),
        (1500, 0, GameSpeed.CLASSICAL),
        (900, 15, GameSpeed.CLASSICAL),  # 900 + 600 = 1500
    ],
)
def test_lichess_speed_cutoffs(initial: int, increment: int, speed: GameSpeed) -> None:
    assert lichess_speed(initial, increment) is speed


def test_estimated_duration_uses_forty_moves() -> None:
    assert estimated_duration_seconds(300, 3) == 420


def test_blitz_table_includes_required_published_rows() -> None:
    required = {
        1225: 700,
        1425: 1000,
        1620: 1300,
        1755: 1500,
        1820: 1600,
        1950: 1800,
        2015: 1900,
        2210: 2200,
        2275: 2300,
    }
    table = dict(LICHESS_BLITZ_TO_CHESS_COM)
    for lichess, chess_com in required.items():
        assert table[lichess] == chess_com


def test_rapid_table_includes_required_published_rows() -> None:
    required = {
        1425: 995,
        1795: 1500,
        2015: 1800,
        2090: 1900,
        2355: 2215,
    }
    table = dict(LICHESS_RAPID_TO_CHESS_COM)
    for lichess, chess_com in required.items():
        assert table[lichess] == chess_com


@pytest.mark.parametrize(
    ("lichess", "chess_com"),
    [
        (1225, 700),
        (1425, 1000),
        (1620, 1300),
        (1755, 1500),
        (1820, 1600),
        (1950, 1800),
        (2015, 1900),
        (2210, 2200),
        (2275, 2300),
    ],
)
def test_blitz_conversion_published_rows(lichess: int, chess_com: int) -> None:
    assert convert_lichess_rating(lichess, BaselineSpeed.BLITZ) == float(chess_com)


@pytest.mark.parametrize(
    ("lichess", "chess_com"),
    [
        (1425, 995),
        (1795, 1500),
        (2015, 1800),
        (2090, 1900),
        (2355, 2215),
    ],
)
def test_rapid_conversion_published_rows(lichess: int, chess_com: int) -> None:
    assert convert_lichess_rating(lichess, BaselineSpeed.RAPID) == float(chess_com)


def test_blitz_and_rapid_tables_are_separate() -> None:
    assert convert_lichess_rating(1755, "blitz") == 1500.0
    assert convert_lichess_rating(1755, "rapid") != convert_lichess_rating(1755, "blitz")


def test_blitz_interpolation_midpoint() -> None:
    # Halfway from Lichess 1225->700 to 1290->800.
    assert convert_lichess_rating(1257.5, "blitz") == pytest.approx(750.0)


def test_rapid_interpolation_midpoint() -> None:
    # Halfway from Lichess 1425->995 to 1490->1085.
    assert convert_lichess_rating(1457.5, "rapid") == pytest.approx(1040.0)


def test_interpolation_on_an_interior_row() -> None:
    table = ((1000, 500), (1100, 600), (1200, 800))
    assert interpolate_rating_table(1100, table) == 600.0
    assert interpolate_rating_table(1150, table) == pytest.approx(700.0)


def test_conversion_clamps_outside_the_table() -> None:
    assert convert_lichess_rating(800, "blitz") == 500.0
    assert convert_lichess_rating(1090, "blitz") == 500.0
    assert convert_lichess_rating(2800, "blitz") == 3000.0
    assert convert_lichess_rating(1000, "rapid") == 815.0
    assert convert_lichess_rating(3000, "rapid") == 2430.0


def test_bullet_uses_blitz_table_and_classical_uses_rapid_table() -> None:
    assert convert_lichess_rating(1755, "bullet") == convert_lichess_rating(1755, "blitz")
    assert convert_lichess_rating(1795, "classical") == convert_lichess_rating(1795, "rapid")


def test_chess_com_ratings_are_used_as_is() -> None:
    assert to_chess_com_rating(1520, platform=RatingPlatform.CHESS_COM, speed="blitz") == 1520.0
    assert to_chess_com_rating(1520, platform="chess.com", speed="rapid") == 1520.0
    assert to_chess_com_rating(1755, platform="lichess", speed="blitz") == 1500.0


def test_bucket_for_rating_converts_lichess_then_buckets() -> None:
    assert (
        bucket_for_rating(1755, platform="lichess", speed="blitz") is RatingBucket.RATING_1300_1600
    )
    assert (
        bucket_for_rating(1520, platform="chess.com", speed="blitz")
        is RatingBucket.RATING_1300_1600
    )
    assert bucket_for_rating(2275, platform="lichess", speed="blitz") is RatingBucket.OVER_2200
