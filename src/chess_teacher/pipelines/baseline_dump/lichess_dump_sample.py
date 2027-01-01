"""Sample rated Lichess dump games for rating-band baselines.

Reads a PGN text stream, or a local PGN / ``.pgn.zst`` path. Does not download
dumps, convert ratings itself, or touch live training or play.

Speed uses Lichess estimated duration ``initial + 40 * increment``:
blitz if ``180 <= duration < 480``, rapid if ``480 <= duration < 1500``.
"""

from __future__ import annotations

import hashlib
import io
import os
import random
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

import chess.pgn

from chess_teacher.utils.logging import get_logger

DEFAULT_GAMES_PER_PLAYER_CAP = 40
DEFAULT_RECORDS_PER_BUCKET_CAP = 100_000
DEFAULT_PROGRESS_INTERVAL_S = 30.0
DEFAULT_PARSE_BATCH_SIZE = 128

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
    records_cap: int = DEFAULT_RECORDS_PER_BUCKET_CAP,
    workers: int = 1,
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
            records_cap=records_cap,
            source_name=str(path),
            derive_chain_seeds=False,
            workers=workers,
        )
    return samples[(speed, bucket)]


def sample_lichess_chains(
    stream: IO[str],
    *,
    chains: Sequence[tuple[str, str]],
    convert_rating: ConvertRating | RatingConverter,
    seed: int,
    games_per_player_cap: int = DEFAULT_GAMES_PER_PLAYER_CAP,
    records_cap: int = DEFAULT_RECORDS_PER_BUCKET_CAP,
    source_name: str,
    derive_chain_seeds: bool = True,
    progress_interval_s: float = DEFAULT_PROGRESS_INTERVAL_S,
    workers: int = 1,
    parse_batch_size: int = DEFAULT_PARSE_BATCH_SIZE,
) -> dict[tuple[str, str], LichessDumpSample]:
    """Sample every requested speed and bucket from one PGN text stream.

    The stream is read once. Headers decide which games can enter a requested
    chain. Only those games get a full move parse, and that parse can run in
    worker processes. Each chain keeps its own per-player reservoirs, so one
    monthly pass can fill every requested baseline. A chain seed is derived
    from ``seed``, speed, and bucket unless ``derive_chain_seeds`` is false.
    """
    if not chains:
        raise ValueError("at least one speed and bucket chain is required")
    if games_per_player_cap < 1:
        raise ValueError("games_per_player_cap must be >= 1")
    if records_cap < 1:
        raise ValueError("records_cap must be >= 1")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if parse_batch_size < 1:
        raise ValueError("parse_batch_size must be >= 1")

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

    rngs = {
        key: random.Random(_chain_seed(seed, key[0], key[1]) if derive_chain_seeds else seed)
        for key in normalized
    }
    reservoirs: dict[tuple[str, str], _ChainReservoir] = {
        key: _ChainReservoir(games_per_player_cap, records_cap, rngs[key]) for key in normalized
    }
    games_read = 0
    games_eligible = 0
    games_candidate = 0
    started_at = time.monotonic()
    last_progress_at = started_at
    chain_label = ",".join(f"{speed}:{bucket}" for speed, bucket in normalized)
    logger.info(
        "Dump sample start source=%s chains=%s seed=%s cap=%s records_cap=%s workers=%s",
        source_name,
        chain_label,
        seed,
        games_per_player_cap,
        records_cap,
        workers,
    )
    pending: list[str] = []

    def flush_pending(pool: ProcessPoolExecutor | None) -> None:
        nonlocal games_eligible, last_progress_at
        if not pending:
            return
        parsed_games = _parse_candidate_batch(pending, pool)
        pending.clear()
        for parsed in parsed_games:
            if parsed is None:
                continue
            games_eligible += 1
            _offer_parsed_game(
                parsed,
                chains=normalized,
                reservoirs=reservoirs,
                convert_rating=convert_rating,
            )
        last_progress_at = _maybe_log_sample_progress(
            games_read=games_read,
            games_eligible=games_eligible,
            games_candidate=games_candidate,
            reservoirs=reservoirs,
            started_at=started_at,
            last_progress_at=last_progress_at,
            progress_interval_s=progress_interval_s,
        )

    pool: ProcessPoolExecutor | None = None
    try:
        if workers > 1:
            pool = ProcessPoolExecutor(max_workers=workers)
        for game_text in iter_pgn_game_texts(stream):
            games_read += 1
            if _game_text_is_candidate(
                game_text,
                chains=normalized,
                convert_rating=convert_rating,
            ):
                games_candidate += 1
                pending.append(game_text)
                if len(pending) >= parse_batch_size:
                    flush_pending(pool)
            last_progress_at = _maybe_log_sample_progress(
                games_read=games_read,
                games_eligible=games_eligible,
                games_candidate=games_candidate,
                reservoirs=reservoirs,
                started_at=started_at,
                last_progress_at=last_progress_at,
                progress_interval_s=progress_interval_s,
            )
        flush_pending(pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    elapsed_s = max(time.monotonic() - started_at, 1e-6)
    logger.info(
        "Dump sample done source=%s games_read=%s candidates=%s eligible=%s "
        "elapsed_s=%.1f rate=%.0f/s %s",
        source_name,
        games_read,
        games_candidate,
        games_eligible,
        elapsed_s,
        games_read / elapsed_s,
        _format_chain_progress(reservoirs),
    )

    samples: dict[tuple[str, str], LichessDumpSample] = {}
    for speed, bucket in normalized:
        chain_reservoirs = reservoirs[(speed, bucket)]
        records = _flatten_reservoirs(chain_reservoirs.players)
        per_player_counts = {
            player: len(chain_reservoirs.players[player].items)
            for player in sorted(chain_reservoirs.players)
            if chain_reservoirs.players[player].items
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
                "records_cap": records_cap,
            },
        )
    return samples


def _progress_due(last_progress_at: float, progress_interval_s: float) -> bool:
    return progress_interval_s > 0 and (time.monotonic() - last_progress_at) >= progress_interval_s


def _format_chain_progress(
    reservoirs: Mapping[tuple[str, str], _ChainReservoir],
) -> str:
    parts: list[str] = []
    for speed, bucket in reservoirs:
        chain = reservoirs[(speed, bucket)]
        parts.append(f"{speed}:{bucket} players={len(chain.players)} records={chain.kept()}")
    return " ".join(parts)


def _maybe_log_sample_progress(
    *,
    games_read: int,
    games_eligible: int,
    games_candidate: int,
    reservoirs: Mapping[tuple[str, str], _ChainReservoir],
    started_at: float,
    last_progress_at: float,
    progress_interval_s: float,
) -> float:
    if not _progress_due(last_progress_at, progress_interval_s):
        return last_progress_at
    elapsed_s = max(time.monotonic() - started_at, 1e-6)
    logger.info(
        "Dump sample progress games_read=%s candidates=%s eligible=%s "
        "elapsed_s=%.1f rate=%.0f/s %s",
        games_read,
        games_candidate,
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


class _ChainReservoir:
    """Keep a bounded, whole-scan sample of labeled sides for one bucket.

    Each player still keeps at most ``player_cap`` games. Once ``record_cap``
    labeled sides are held, later sides replace a random kept side with the
    usual reservoir probability, so the kept set is not biased toward the
    start of the dump.
    """

    def __init__(self, player_cap: int, record_cap: int, rng: random.Random) -> None:
        self.player_cap = player_cap
        self.record_cap = record_cap
        self.rng = rng
        self.seen = 0
        self.players: dict[str, _PlayerReservoir] = {}

    def kept(self) -> int:
        return sum(len(reservoir.items) for reservoir in self.players.values())

    def offer(self, record: SampledGameRecord) -> None:
        self.seen += 1
        reservoir = self.players.get(record.label_player)
        if reservoir is None:
            reservoir = _PlayerReservoir(self.player_cap, self.rng)
            self.players[record.label_player] = reservoir
        would_grow = len(reservoir.items) < reservoir.cap
        if self.kept() < self.record_cap or not would_grow:
            reservoir.offer(record)
            if not reservoir.items:
                del self.players[record.label_player]
            return
        if self.rng.randrange(self.seen) >= self.record_cap:
            if not reservoir.items:
                del self.players[record.label_player]
            return
        self._drop_random()
        if record.label_player not in self.players:
            self.players[record.label_player] = reservoir
        reservoir.offer(record)

    def _drop_random(self) -> None:
        pick = self.rng.randrange(self.kept())
        for player, reservoir in list(self.players.items()):
            if pick < len(reservoir.items):
                reservoir.items.pop(pick)
                if not reservoir.items:
                    del self.players[player]
                return
            pick -= len(reservoir.items)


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


def default_sample_workers() -> int:
    """Leave one CPU for download and decompression when the host has more than one."""
    cpu_count = os.cpu_count() or 1
    return max(1, cpu_count - 1)


def iter_pgn_game_texts(stream: IO[str]) -> Iterator[str]:
    """Yield one PGN game at a time without parsing moves."""
    buf: list[str] = []
    for line in stream:
        if line.startswith("[Event ") and buf and any(part.strip() for part in buf):
            yield "".join(buf)
            buf = [line]
            continue
        buf.append(line)
    if buf and any(part.strip() for part in buf):
        yield "".join(buf)


def parse_pgn_headers(game_text: str) -> dict[str, str]:
    """Read PGN tag pairs from the header block of one game."""
    headers: dict[str, str] = {}
    for raw_line in game_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("["):
            break
        if not line.endswith("]") or " " not in line:
            continue
        key, raw_value = line[1:-1].split(" ", 1)
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]
        headers[key] = value
    return headers


def _game_text_is_candidate(
    game_text: str,
    *,
    chains: Sequence[tuple[str, str]],
    convert_rating: ConvertRating | RatingConverter,
) -> bool:
    headers = parse_pgn_headers(game_text)
    speed = _eligible_speed_from_headers(headers)
    if speed is None:
        return False
    white_rating = _parse_elo(headers.get("WhiteElo"))
    black_rating = _parse_elo(headers.get("BlackElo"))
    if white_rating is None or black_rating is None:
        return False
    white_converted = convert_rating(white_rating, speed)
    black_converted = convert_rating(black_rating, speed)
    for chain_speed, bucket in chains:
        if chain_speed != speed:
            continue
        if rating_in_bucket(white_converted, bucket) or rating_in_bucket(black_converted, bucket):
            return True
    return False


def _eligible_speed_from_headers(headers: Mapping[str, str]) -> str | None:
    if not _is_rated_standard(headers):
        return None
    if _has_bot_title(headers):
        return None
    time_control = parse_time_control(headers.get("TimeControl"))
    if time_control is None:
        return None
    speed = lichess_speed_from_duration(estimated_duration_seconds(*time_control))
    if speed is None:
        return None
    white = (headers.get("White") or "").strip()
    black = (headers.get("Black") or "").strip()
    if not white or not black or white == "?" or black == "?":
        return None
    return speed


def _parse_candidate_batch(
    game_texts: Sequence[str],
    pool: ProcessPoolExecutor | None,
) -> list[_ParsedGame | None]:
    if pool is None:
        return [_parse_game_text(game_text) for game_text in game_texts]
    return list(pool.map(_parse_game_text, game_texts, chunksize=8))


def _parse_game_text(game_text: str) -> _ParsedGame | None:
    game = chess.pgn.read_game(io.StringIO(game_text))
    if game is None:
        return None
    return _parse_eligible_game(game, requested_speed=None)


def _offer_parsed_game(
    parsed: _ParsedGame,
    *,
    chains: Sequence[tuple[str, str]],
    reservoirs: dict[tuple[str, str], _ChainReservoir],
    convert_rating: ConvertRating | RatingConverter,
) -> None:
    for speed, bucket in chains:
        if parsed.speed != speed:
            continue
        chain = reservoirs[(speed, bucket)]
        for record in _label_records(
            parsed,
            speed=speed,
            bucket=bucket,
            convert_rating=convert_rating,
        ):
            chain.offer(record)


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


def _is_rated_standard(headers: Mapping[str, str]) -> bool:
    event = (headers.get("Event") or "").strip().lower()
    if "rated" not in event:
        return False
    variant = (headers.get("Variant") or "").strip().lower()
    if variant and variant not in {"standard", "chess", "normal"}:
        return False
    return True


def _has_bot_title(headers: Mapping[str, str]) -> bool:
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
