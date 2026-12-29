"""Rating buckets, Lichess speed, and Chess.com conversion for frozen baselines.

Chess.com ratings are the bucket scale. Lichess ratings convert through the
July 2026 ChessGoals paired-player tables, separately for blitz and rapid.
Chess.com ratings are used as-is.

Lichess speed uses estimated duration ``initial + 40 * increment`` with
Lichess cutoffs (blitz below 480s), not the app's current 600s blitz cutoff.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

TABLE_VERSION = "chessgoals-2026-07"

# Lichess estimated-duration cutoffs (seconds). Ultra-bullet is below 30.
_ULTRA_BULLET_MAX_EXCLUSIVE = 30
_BULLET_MAX_EXCLUSIVE = 180
_BLITZ_MAX_EXCLUSIVE = 480
_RAPID_MAX_EXCLUSIVE = 1500
_LICHESS_INCREMENT_MOVES = 40


class RatingBucket(StrEnum):
    UNDER_700 = "under_700"
    RATING_700_1000 = "700_1000"
    RATING_1000_1300 = "1000_1300"
    RATING_1300_1600 = "1300_1600"
    RATING_1600_1900 = "1600_1900"
    RATING_1900_2200 = "1900_2200"
    OVER_2200 = "over_2200"


class GameSpeed(StrEnum):
    ULTRA_BULLET = "ultra_bullet"
    BULLET = "bullet"
    BLITZ = "blitz"
    RAPID = "rapid"
    CLASSICAL = "classical"


class BaselineSpeed(StrEnum):
    BLITZ = "blitz"
    RAPID = "rapid"


class RatingPlatform(StrEnum):
    CHESS_COM = "chess_com"
    LICHESS = "lichess"


RATING_BUCKETS: tuple[RatingBucket, ...] = tuple(RatingBucket)
BASELINE_SPEEDS: tuple[BaselineSpeed, ...] = (BaselineSpeed.BLITZ, BaselineSpeed.RAPID)

# Lower inclusive, upper exclusive. Under 700 is rating < 700. Over 2200 is >= 2200.
_BUCKET_BOUNDS: tuple[tuple[RatingBucket, float | None, float | None], ...] = (
    (RatingBucket.UNDER_700, None, 700.0),
    (RatingBucket.RATING_700_1000, 700.0, 1000.0),
    (RatingBucket.RATING_1000_1300, 1000.0, 1300.0),
    (RatingBucket.RATING_1300_1600, 1300.0, 1600.0),
    (RatingBucket.RATING_1600_1900, 1600.0, 1900.0),
    (RatingBucket.RATING_1900_2200, 1900.0, 2200.0),
    (RatingBucket.OVER_2200, 2200.0, None),
)

# July 2026 ChessGoals: Lichess blitz -> Chess.com blitz (paired-player rows).
LICHESS_BLITZ_TO_CHESS_COM: tuple[tuple[int, int], ...] = (
    (1090, 500),
    (1160, 600),
    (1225, 700),
    (1290, 800),
    (1360, 900),
    (1425, 1000),
    (1490, 1100),
    (1525, 1150),
    (1555, 1200),
    (1590, 1250),
    (1620, 1300),
    (1655, 1350),
    (1685, 1400),
    (1720, 1450),
    (1755, 1500),
    (1785, 1550),
    (1820, 1600),
    (1850, 1650),
    (1885, 1700),
    (1915, 1750),
    (1950, 1800),
    (1980, 1850),
    (2015, 1900),
    (2045, 1950),
    (2080, 2000),
    (2145, 2100),
    (2210, 2200),
    (2275, 2300),
    (2340, 2400),
    (2410, 2500),
    (2475, 2600),
    (2540, 2700),
    (2610, 2800),
    (2675, 2900),
    (2745, 3000),
)

# July 2026 ChessGoals, same typical-player row: Lichess rapid -> Chess.com rapid.
LICHESS_RAPID_TO_CHESS_COM: tuple[tuple[int, int], ...] = (
    (1290, 815),
    (1360, 905),
    (1425, 995),
    (1490, 1085),
    (1555, 1170),
    (1615, 1255),
    (1680, 1340),
    (1710, 1380),
    (1740, 1420),
    (1765, 1460),
    (1795, 1500),
    (1825, 1540),
    (1850, 1580),
    (1880, 1620),
    (1905, 1655),
    (1935, 1690),
    (1960, 1730),
    (1990, 1765),
    (2015, 1800),
    (2040, 1835),
    (2065, 1870),
    (2090, 1900),
    (2115, 1935),
    (2140, 1965),
    (2165, 1995),
    (2215, 2055),
    (2260, 2110),
    (2310, 2165),
    (2355, 2215),
    (2400, 2260),
    (2445, 2300),
    (2490, 2340),
    (2530, 2375),
    (2575, 2405),
    (2615, 2430),
)

_SPEED_ALIASES: dict[str, GameSpeed] = {
    "ultra_bullet": GameSpeed.ULTRA_BULLET,
    "ultrabullet": GameSpeed.ULTRA_BULLET,
    "ultra-bullet": GameSpeed.ULTRA_BULLET,
    "bullet": GameSpeed.BULLET,
    "blitz": GameSpeed.BLITZ,
    "rapid": GameSpeed.RAPID,
    "classical": GameSpeed.CLASSICAL,
}

_PLATFORM_ALIASES: dict[str, RatingPlatform] = {
    "chess_com": RatingPlatform.CHESS_COM,
    "chess.com": RatingPlatform.CHESS_COM,
    "chesscom": RatingPlatform.CHESS_COM,
    "lichess": RatingPlatform.LICHESS,
}


def rating_bucket(chess_com_rating: float) -> RatingBucket:
    """Place a Chess.com-scale rating in one bucket. Lower inclusive, upper exclusive."""
    rating = float(chess_com_rating)
    for bucket, lower, upper in _BUCKET_BOUNDS:
        if lower is not None and rating < lower:
            continue
        if upper is not None and rating >= upper:
            continue
        return bucket
    raise ValueError(f"rating {chess_com_rating!r} did not match a bucket")


def estimated_duration_seconds(initial_seconds: int, increment_seconds: int = 0) -> int:
    """Lichess estimated game duration: initial seconds plus 40 times increment."""
    return int(initial_seconds) + _LICHESS_INCREMENT_MOVES * int(increment_seconds)


def lichess_speed(initial_seconds: int, increment_seconds: int = 0) -> GameSpeed:
    """Classify a Lichess clock with Lichess cutoffs, including ultra-bullet."""
    estimate = estimated_duration_seconds(initial_seconds, increment_seconds)
    if estimate < _ULTRA_BULLET_MAX_EXCLUSIVE:
        return GameSpeed.ULTRA_BULLET
    if estimate < _BULLET_MAX_EXCLUSIVE:
        return GameSpeed.BULLET
    if estimate < _BLITZ_MAX_EXCLUSIVE:
        return GameSpeed.BLITZ
    if estimate < _RAPID_MAX_EXCLUSIVE:
        return GameSpeed.RAPID
    return GameSpeed.CLASSICAL


def parse_game_speed(speed: GameSpeed | BaselineSpeed | str) -> GameSpeed:
    """Normalize a speed label to ``GameSpeed``."""
    if isinstance(speed, GameSpeed):
        return speed
    if isinstance(speed, BaselineSpeed):
        return GameSpeed(speed.value)
    key = str(speed).strip().lower().replace(" ", "_")
    parsed = _SPEED_ALIASES.get(key)
    if parsed is None:
        raise ValueError(f"unknown game speed: {speed!r}")
    return parsed


def parse_rating_platform(platform: RatingPlatform | str) -> RatingPlatform:
    """Normalize a platform label to ``RatingPlatform``."""
    if isinstance(platform, RatingPlatform):
        return platform
    key = str(platform).strip().lower().replace(" ", "_")
    parsed = _PLATFORM_ALIASES.get(key)
    if parsed is None:
        raise ValueError(f"unknown rating platform: {platform!r}")
    return parsed


def baseline_speed_for(speed: GameSpeed | BaselineSpeed | str) -> BaselineSpeed:
    """Map a game speed onto the blitz or rapid baseline.

    Bullet and ultra-bullet use the blitz baseline. Classical uses rapid.
    """
    game_speed = parse_game_speed(speed)
    if game_speed in (GameSpeed.ULTRA_BULLET, GameSpeed.BULLET, GameSpeed.BLITZ):
        return BaselineSpeed.BLITZ
    return BaselineSpeed.RAPID


def interpolate_rating_table(
    lichess_rating: float,
    table: Sequence[tuple[int, int]],
) -> float:
    """Linearly interpolate a Lichess->Chess.com table. Clamp outside the ends."""
    if not table:
        raise ValueError("rating table is empty")
    rating = float(lichess_rating)
    first_lichess, first_chess_com = table[0]
    last_lichess, last_chess_com = table[-1]
    if rating <= first_lichess:
        return float(first_chess_com)
    if rating >= last_lichess:
        return float(last_chess_com)
    for index in range(1, len(table)):
        left_lichess, left_chess_com = table[index - 1]
        right_lichess, right_chess_com = table[index]
        if rating > right_lichess:
            continue
        if rating == right_lichess:
            return float(right_chess_com)
        span = float(right_lichess - left_lichess)
        weight = (rating - float(left_lichess)) / span
        return float(left_chess_com) + weight * float(right_chess_com - left_chess_com)
    return float(last_chess_com)


def convert_lichess_rating(
    lichess_rating: float,
    speed: GameSpeed | BaselineSpeed | str,
) -> float:
    """Convert a Lichess rating to Chess.com with the blitz or rapid table."""
    baseline = baseline_speed_for(speed)
    table = (
        LICHESS_BLITZ_TO_CHESS_COM
        if baseline is BaselineSpeed.BLITZ
        else LICHESS_RAPID_TO_CHESS_COM
    )
    return interpolate_rating_table(lichess_rating, table)


def to_chess_com_rating(
    rating: float,
    *,
    platform: RatingPlatform | str,
    speed: GameSpeed | BaselineSpeed | str,
) -> float:
    """Chess.com ratings stay as-is. Lichess ratings convert for the mapped speed."""
    if parse_rating_platform(platform) is RatingPlatform.CHESS_COM:
        return float(rating)
    return convert_lichess_rating(rating, speed)


# Representative Chess.com rating used as the arena starting anchor.
# Open buckets use a point inside the band: 600 below 700, 2350 at 2200+.
_BUCKET_ARENA_RATING: dict[RatingBucket, int] = {
    RatingBucket.UNDER_700: 600,
    RatingBucket.RATING_700_1000: 850,
    RatingBucket.RATING_1000_1300: 1150,
    RatingBucket.RATING_1300_1600: 1450,
    RatingBucket.RATING_1600_1900: 1750,
    RatingBucket.RATING_1900_2200: 2050,
    RatingBucket.OVER_2200: 2350,
}


def bucket_arena_rating(bucket: RatingBucket | str) -> int:
    """Chess.com rating that represents one baseline bucket in the Elo arena."""
    key = bucket if isinstance(bucket, RatingBucket) else RatingBucket(bucket)
    return _BUCKET_ARENA_RATING[key]


def bucket_for_rating(
    rating: float,
    *,
    platform: RatingPlatform | str,
    speed: GameSpeed | BaselineSpeed | str,
) -> RatingBucket:
    """Convert to Chess.com if needed, then assign the rating bucket."""
    return rating_bucket(to_chess_com_rating(rating, platform=platform, speed=speed))
