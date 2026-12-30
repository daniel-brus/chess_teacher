"""Sample rated Lichess dump games for rating-band baselines.

Reads a PGN text stream, or a local PGN / ``.pgn.zst`` path. Does not download
dumps, convert ratings itself, or touch live training or play.

Speed uses Lichess estimated duration ``initial + 40 * increment``:
blitz if ``180 <= duration < 480``, rapid if ``480 <= duration < 1500``.
"""

from __future__ import annotations

import hashlib
import random
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol, TextIO, cast

import chess.pgn

from chess_teacher.utils.logging import get_logger

DEFAULT_GAMES_PER_PLAYER_CAP = 40
DEFAULT_PROGRESS_INTERVAL_S = 30.0

logger = get_logger()

BLITZ_DURATION_MIN = 180
BLITZ_DURATION_MAX = 480  # exclusive
RAPID_DURATION_MIN = 480
RAPID_DURATION_MAX = 1500  # exclusive

BASELINE_SPEEDS = frozenset({"blitz", "rapid"})

# Chess.com-scale buckets. Lower bound inclusive, upper bound exclusive.
# Under 700 is below 700. Over 2200 is 2200 and above.
RATING_BUCKET_BOUNDS: dict[str, tuple[int | None, int | None]] = {
    "under_700": (None, 700),
    "700_1000": (700, 1000),
    "1000_1300": (1000, 1300),
    "1300_1600": (1300, 1600),
    "1600_1900": (1600, 1900),
    "1900_2200": (1900, 2200),
    "over_2200": (2200, None),
}

RatingConverter = Callable[[int, str], int]


class ConvertRating(Protocol):
    """Map a Lichess rating onto the Chess.com scale for one speed."""

    def __call__(self, lichess_rating: int, speed: str) -> int: ...


@dataclass(frozen=True)
class SampledGameRecord:
    """One labeled side of a sampled dump game."""

    game_id: str
    site: str
    speed: str
    white: str
    black: str
    white_rating: int
    black_rating: int
    white_rating_converted: int
    black_rating_converted: int
    moves_uci: tuple[str, ...]
    moves_san: tuple[str, ...]
    label_side: str
    label_player: str
    pgn: str
    initial_seconds: int
    increment_seconds: int


@dataclass(frozen=True)
class LichessDumpSample:
    """Sampled records plus the manifest for one speed and bucket."""

    records: tuple[SampledGameRecord, ...]
    manifest: dict[str, object]


def estimated_duration_seconds(initial: int, increment: int) -> int:
    """Lichess estimated game duration in seconds."""
    return initial + 40 * increment


def lichess_speed_from_duration(duration: int) -> str | None:
    """Return ``blitz`` or ``rapid`` when duration is in those bands."""
    if BLITZ_DURATION_MIN <= duration < BLITZ_DURATION_MAX:
        return "blitz"
    if RAPID_DURATION_MIN <= duration < RAPID_DURATION_MAX:
        return "rapid"
    return None


def parse_time_control(value: str | None) -> tuple[int, int] | None:
    """Parse a PGN ``TimeControl`` of the form ``initial+increment``."""
    if value is None:
        return None
    text = value.strip()
    if not text or text in {"-", "?"}:
        return None
    if "+" in text:
        initial_text, increment_text = text.split("+", 1)
    else:
        initial_text, increment_text = text, "0"
    try:
        initial = int(initial_text)
        increment = int(increment_text)
    except ValueError:
        return None
    if initial < 0 or increment < 0:
        return None
    return initial, increment


def rating_in_bucket(converted_rating: int, bucket: str) -> bool:
    """Return whether a Chess.com-scale rating falls in ``bucket``."""
    try:
        low, high = RATING_BUCKET_BOUNDS[bucket]
    except KeyError as exc:
        known = ", ".join(RATING_BUCKET_BOUNDS)
        raise ValueError(f"unknown rating bucket {bucket!r}; expected one of: {known}") from exc
    if low is not None and converted_rating < low:
        return False
    if high is not None and converted_rating >= high:
        return False
    return True


def sample_lichess_dump(
    source_path: str | Path,
    *,
    speed: str,
    bucket: str,
    convert_rating: ConvertRating | RatingConverter,
    seed: int,
    games_per_player_cap: int = DEFAULT_GAMES_PER_PLAYER_CAP,
) -> LichessDumpSample:
    """Sample labeled sides from a local Lichess PGN or PGN.zst dump.

    ``convert_rating(lichess_rating, speed)`` must return a Chess.com-scale
    rating. Sampling is deterministic for a given file, seed, and filters.
    """
    path = Path(source_path)
    with _open_pgn_text(path) as stream:
        samples = sample_lichess_chains(
            stream,
            chains=((speed, bucket),),
            convert_rating=convert_rating,
            seed=seed,
            games_per_player_cap=games_per_player_cap,
            source_name=str(path),
            derive_chain_seeds=False,
        )
    return samples[(speed, bucket)]


def sample_lichess_chains(
    stream: IO[str],
    *,
    chains: Sequence[tuple[str, str]],
    convert_rating: ConvertRating | RatingConverter,
    seed: int,
    games_per_player_cap: int = DEFAULT_GAMES_PER_PLAYER_CAP,
    source_name: str,
    derive_chain_seeds: bool = True,
    progress_interval_s: float = DEFAULT_PROGRESS_INTERVAL_S,
) -> dict[tuple[str, str], LichessDumpSample]:
    """Sample every requested speed and bucket from one PGN text stream.

    The stream is read once. Each chain keeps its own per-player reservoirs, so
    one monthly pass can fill every requested baseline. A chain seed is derived
    from ``seed``, speed, and bucket unless ``derive_chain_seeds`` is false.
    """
    if not chains:
        raise ValueError("at least one speed and bucket chain is required")
    if games_per_player_cap < 1:
        raise ValueError("games_per_player_cap must be >= 1")

    normalized: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for speed, bucket in chains:
        if speed not in BASELINE_SPEEDS:
            raise ValueError(f"speed must be 'blitz' or 'rapid', got {speed!r}")
        if bucket not in RATING_BUCKET_BOUNDS:
            known = ", ".join(RATING_BUCKET_BOUNDS)
            raise ValueError(f"unknown rating bucket {bucket!r}; expected one of: {known}")
        key = (speed, bucket)
        if key in seen:
            raise ValueError(f"duplicate dump chain {speed} {bucket}")
        seen.add(key)
        normalized.append(key)

    reservoirs: dict[tuple[str, str], dict[str, _PlayerReservoir]] = {key: {} for key in normalized}
    rngs = {
        key: random.Random(_chain_seed(seed, key[0], key[1]) if derive_chain_seeds else seed)
        for key in normalized
    }
    games_read = 0
    games_eligible = 0
    started_at = time.monotonic()
    last_progress_at = started_at
    chain_label = ",".join(f"{speed}:{bucket}" for speed, bucket in normalized)
    logger.info(
        "Dump sample start source=%s chains=%s seed=%s cap=%s",
        source_name,
        chain_label,
        seed,
        games_per_player_cap,
    )
    for game in _iter_pgn_games(stream):
        games_read += 1
        parsed = _parse_eligible_game(game, requested_speed=None)
        if parsed is None:
            last_progress_at = _maybe_log_sample_progress(
                games_read=games_read,
                games_eligible=games_eligible,
                reservoirs=reservoirs,
                started_at=started_at,
                last_progress_at=last_progress_at,
                progress_interval_s=progress_interval_s,
            )
            continue
        games_eligible += 1
        for speed, bucket in normalized:
            if parsed.speed != speed:
                continue
            chain_reservoirs = reservoirs[(speed, bucket)]
            rng = rngs[(speed, bucket)]
            for record in _label_records(
                parsed,
                speed=speed,
                bucket=bucket,
                convert_rating=convert_rating,
            ):
                reservoir = chain_reservoirs.get(record.label_player)
                if reservoir is None:
                    reservoir = _PlayerReservoir(games_per_player_cap, rng)
                    chain_reservoirs[record.label_player] = reservoir
                reservoir.offer(record)
        last_progress_at = _maybe_log_sample_progress(
            games_read=games_read,
            games_eligible=games_eligible,
            reservoirs=reservoirs,
            started_at=started_at,
            last_progress_at=last_progress_at,
            progress_interval_s=progress_interval_s,
        )

    elapsed_s = max(time.monotonic() - started_at, 1e-6)
    logger.info(
        "Dump sample done source=%s games_read=%s eligible=%s elapsed_s=%.1f rate=%.0f/s %s",
        source_name,
        games_read,
        games_eligible,
        elapsed_s,
        games_read / elapsed_s,
        _format_chain_progress(reservoirs),
    )

    samples: dict[tuple[str, str], LichessDumpSample] = {}
    for speed, bucket in normalized:
        chain_reservoirs = reservoirs[(speed, bucket)]
        records = _flatten_reservoirs(chain_reservoirs)
        per_player_counts = {
            player: len(chain_reservoirs[player].items)
            for player in sorted(chain_reservoirs)
            if chain_reservoirs[player].items
        }
        kept_game_ids = {record.game_id for record in records}
        samples[(speed, bucket)] = LichessDumpSample(
            records=records,
            manifest={
                "source_path": source_name,
                "seed": seed,
                "speed": speed,
                "bucket": bucket,
                "games_read": games_read,
                "games_kept": len(kept_game_ids),
                "players_kept": len(per_player_counts),
                "per_player_counts": per_player_counts,
                "games_per_player_cap": games_per_player_cap,
            },
        )
    return samples


def _progress_due(last_progress_at: float, progress_interval_s: float) -> bool:
    return progress_interval_s > 0 and (time.monotonic() - last_progress_at) >= progress_interval_s


def _format_chain_progress(
    reservoirs: Mapping[tuple[str, str], Mapping[str, _PlayerReservoir]],
) -> str:
    parts: list[str] = []
    for speed, bucket in reservoirs:
        players = reservoirs[(speed, bucket)]
        records = sum(len(reservoir.items) for reservoir in players.values())
        parts.append(f"{speed}:{bucket} players={len(players)} records={records}")
    return " ".join(parts)


def _maybe_log_sample_progress(
    *,
    games_read: int,
    games_eligible: int,
    reservoirs: Mapping[tuple[str, str], Mapping[str, _PlayerReservoir]],
    started_at: float,
    last_progress_at: float,
    progress_interval_s: float,
) -> float:
    if not _progress_due(last_progress_at, progress_interval_s):
        return last_progress_at
    elapsed_s = max(time.monotonic() - started_at, 1e-6)
    logger.info(
        "Dump sample progress games_read=%s eligible=%s elapsed_s=%.1f rate=%.0f/s %s",
        games_read,
        games_eligible,
        elapsed_s,
        games_read / elapsed_s,
        _format_chain_progress(reservoirs),
    )
    return time.monotonic()


def _chain_seed(seed: int, speed: str, bucket: str) -> int:
    digest = hashlib.sha256(f"{seed}:{speed}:{bucket}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass
class _ParsedGame:
    game_id: str
    site: str
    speed: str
    white: str
    black: str
    white_rating: int
    black_rating: int
    moves_uci: tuple[str, ...]
    moves_san: tuple[str, ...]
    pgn: str
    initial_seconds: int
    increment_seconds: int


class _PlayerReservoir:
    """Algorithm R reservoir so a heavy player cannot fill the sample."""

    def __init__(self, cap: int, rng: random.Random) -> None:
        self.cap = cap
        self.rng = rng
        self.seen = 0
        self.items: list[SampledGameRecord] = []

    def offer(self, record: SampledGameRecord) -> None:
        self.seen += 1
        if len(self.items) < self.cap:
            self.items.append(record)
            return
        index = self.rng.randrange(self.seen)
        if index < self.cap:
            self.items[index] = record


def _flatten_reservoirs(
    reservoirs: Mapping[str, _PlayerReservoir],
) -> tuple[SampledGameRecord, ...]:
    records: list[SampledGameRecord] = []
    for player in sorted(reservoirs):
        records.extend(reservoirs[player].items)
    records.sort(key=lambda record: (record.game_id, record.label_side, record.label_player))
    return tuple(records)


def _label_records(
    parsed: _ParsedGame,
    *,
    speed: str,
    bucket: str,
    convert_rating: ConvertRating | RatingConverter,
) -> Iterator[SampledGameRecord]:
    white_converted = convert_rating(parsed.white_rating, speed)
    black_converted = convert_rating(parsed.black_rating, speed)
    sides = (
        ("white", parsed.white, white_converted),
        ("black", parsed.black, black_converted),
    )
    for label_side, label_player, converted in sides:
        if not rating_in_bucket(converted, bucket):
            continue
        yield SampledGameRecord(
            game_id=parsed.game_id,
            site=parsed.site,
            speed=parsed.speed,
            white=parsed.white,
            black=parsed.black,
            white_rating=parsed.white_rating,
            black_rating=parsed.black_rating,
            white_rating_converted=white_converted,
            black_rating_converted=black_converted,
            moves_uci=parsed.moves_uci,
            moves_san=parsed.moves_san,
            label_side=label_side,
            label_player=label_player,
            pgn=parsed.pgn,
            initial_seconds=parsed.initial_seconds,
            increment_seconds=parsed.increment_seconds,
        )


def _parse_eligible_game(
    game: chess.pgn.Game,
    *,
    requested_speed: str | None,
) -> _ParsedGame | None:
    headers = game.headers
    if not _is_rated_standard(headers):
        return None
    if _has_bot_title(headers):
        return None
    time_control = parse_time_control(headers.get("TimeControl"))
    if time_control is None:
        return None
    duration = estimated_duration_seconds(*time_control)
    speed = lichess_speed_from_duration(duration)
    if speed is None or (requested_speed is not None and speed != requested_speed):
        return None
    white_rating = _parse_elo(headers.get("WhiteElo"))
    black_rating = _parse_elo(headers.get("BlackElo"))
    if white_rating is None or black_rating is None:
        return None
    white = (headers.get("White") or "").strip()
    black = (headers.get("Black") or "").strip()
    if not white or not black or white == "?" or black == "?":
        return None
    moves_uci, moves_san = _mainline_moves(game)
    if not moves_uci:
        return None
    site = (headers.get("Site") or "").strip()
    game_id = _game_id_from_site(site) or _fallback_game_id(white, black, moves_uci)
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return _ParsedGame(
        game_id=game_id,
        site=site,
        speed=speed,
        white=white,
        black=black,
        white_rating=white_rating,
        black_rating=black_rating,
        moves_uci=moves_uci,
        moves_san=moves_san,
        pgn=game.accept(exporter),
        initial_seconds=time_control[0],
        increment_seconds=time_control[1],
    )


def _is_rated_standard(headers: chess.pgn.Headers) -> bool:
    event = (headers.get("Event") or "").strip().lower()
    if "rated" not in event:
        return False
    variant = (headers.get("Variant") or "").strip().lower()
    if variant and variant not in {"standard", "chess", "normal"}:
        return False
    return True


def _has_bot_title(headers: chess.pgn.Headers) -> bool:
    for key in ("WhiteTitle", "BlackTitle"):
        title = (headers.get(key) or "").strip().upper()
        if title == "BOT":
            return True
    return False


def _parse_elo(value: str | None) -> int | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text == "?":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _mainline_moves(game: chess.pgn.Game) -> tuple[tuple[str, ...], tuple[str, ...]]:
    board = game.board()
    uci_moves: list[str] = []
    san_moves: list[str] = []
    node: chess.pgn.Game | chess.pgn.ChildNode = game
    while node.variations:
        next_node = node.variation(0)
        move = next_node.move
        if move is None:
            break
        san_moves.append(board.san(move))
        uci_moves.append(move.uci())
        board.push(move)
        node = next_node
    return tuple(uci_moves), tuple(san_moves)


def _game_id_from_site(site: str) -> str | None:
    if not site:
        return None
    trimmed = site.rstrip("/")
    if "/" not in trimmed:
        return trimmed
    return trimmed.rsplit("/", 1)[-1] or None


def _fallback_game_id(white: str, black: str, moves_uci: tuple[str, ...]) -> str:
    return f"{white}-vs-{black}-{'-'.join(moves_uci[:8])}"


def _iter_pgn_games(stream: IO[str]) -> Iterator[chess.pgn.Game]:
    while True:
        game = chess.pgn.read_game(cast(TextIO, stream))
        if game is None:
            break
        yield game


def _zstd_decompress_command(path: Path) -> list[str]:
    zstd = shutil.which("zstd")
    if zstd is not None:
        return [zstd, "-dc", "--", str(path)]
    pzstd = shutil.which("pzstd")
    if pzstd is not None:
        return [pzstd, "-dc", str(path)]
    raise FileNotFoundError("zstd or pzstd is required to read a .zst dump")


@contextmanager
def _open_pgn_text(path: Path) -> Iterator[IO[str]]:
    if str(path).endswith(".zst"):
        command = _zstd_decompress_command(path)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        stdout = process.stdout
        if stdout is None:
            process.kill()
            raise RuntimeError("failed to open zstd stdout")
        try:
            yield stdout
        finally:
            stdout.close()
            stderr_text = ""
            if process.stderr is not None:
                stderr_text = process.stderr.read()
                process.stderr.close()
            return_code = process.wait()
            if return_code != 0:
                detail = stderr_text.strip() or f"exit {return_code}"
                raise RuntimeError(f"failed to decompress {path}: {detail}")
        return

    handle: IO[str] = path.open(encoding="utf-8")
    try:
        yield handle
    finally:
        handle.close()
