"""Path helpers for closed log segment keys in object storage."""

from __future__ import annotations

from datetime import date
from pathlib import PurePosixPath

CLOSED_LOG_STORAGE_PREFIX = "logs/python/buffer/closed"
PROCESSED_LOG_STORAGE_PREFIX = "logs/python/buffer/processed"
UNKNOWN_HOSTNAME = "unknown"


def relative_closed_log_key(
    source_file: str,
    *,
    prefix: str = CLOSED_LOG_STORAGE_PREFIX,
) -> str:
    """Return the path under ``prefix`` for a storage key."""
    full_prefix = f"{prefix}/"
    if source_file.startswith(full_prefix):
        return source_file[len(full_prefix) :]
    return source_file


def parse_closed_log_path_date(relative_key: str) -> date | None:
    """
    Parse the log segment date from a key relative to ``CLOSED_LOG_STORAGE_PREFIX``.

    Expected layout: ``{YYYY}/{MM}/{DD}/{hostname}/{segment}.log``
    """
    parts = PurePosixPath(relative_key).parts
    if len(parts) < 4:
        return None
    try:
        return date(int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def parse_closed_log_hostname(
    source_file: str,
    *,
    prefix: str = CLOSED_LOG_STORAGE_PREFIX,
) -> str:
    """
    Parse hostname/pod from a closed log segment storage key.

    Expected layout: ``.../closed/{YYYY}/{MM}/{DD}/{hostname}/{segment}.log``
    """
    relative = relative_closed_log_key(source_file, prefix=prefix)
    if parse_closed_log_path_date(relative) is None:
        return UNKNOWN_HOSTNAME
    parts = PurePosixPath(relative).parts
    if len(parts) >= 4:
        return parts[3]
    return UNKNOWN_HOSTNAME


def log_source_hostname(source_file: str) -> str:
    """Hostname from a closed or processed log key.

    Same rules as :func:`parse_closed_log_hostname` for each buffer folder.
    Any other path, including an invalid calendar date, is ``unknown``.
    """
    for prefix in (CLOSED_LOG_STORAGE_PREFIX, PROCESSED_LOG_STORAGE_PREFIX):
        if source_file.startswith(f"{prefix}/"):
            return parse_closed_log_hostname(source_file, prefix=prefix)
    return UNKNOWN_HOSTNAME


def log_source_hostname_sql(source_column: str) -> str:
    """SQL ``CASE`` for :func:`log_source_hostname`.

    ``source_column`` is a SQL expression. Layout is
    ``logs/python/buffer/{closed|processed}/YYYY/MM/DD/{hostname}/file``.
    Digit checks run before integer casts so a bad path does not abort the query.
    """

    def part(index: int) -> str:
        return f"split_part({source_column}, '/', {index})"

    year = f"{part(5)}::int"
    month = part(6)
    day = f"{part(7)}::int"
    leap = f"(({year} % 4 = 0 AND {year} % 100 <> 0) OR ({year} % 400 = 0))"
    prefix_ok = " AND ".join((
        f"{part(1)} = 'logs'",
        f"{part(2)} = 'python'",
        f"{part(3)} = 'buffer'",
        f"{part(4)} IN ('closed', 'processed')",
        f"{part(5)} ~ '^[0-9]{{4}}$'",
        f"{part(6)} ~ '^[0-9]{{2}}$'",
        f"{part(7)} ~ '^[0-9]{{2}}$'",
        f"{part(8)} <> ''",
    ))
    invalid_date = " OR ".join((
        f"{year} NOT BETWEEN 1 AND 9999",
        f"{month} NOT IN ('01','02','03','04','05','06','07','08','09','10','11','12')",
        f"({month} IN ('01','03','05','07','08','10','12') AND {day} NOT BETWEEN 1 AND 31)",
        f"({month} IN ('04','06','09','11') AND {day} NOT BETWEEN 1 AND 30)",
        (f"({month} = '02' AND {day} NOT BETWEEN 1 AND 28 AND NOT ({day} = 29 AND {leap}))"),
    ))
    unknown = "'" + UNKNOWN_HOSTNAME + "'"
    return (
        f"CASE WHEN NOT ({prefix_ok}) THEN {unknown} "
        f"WHEN {invalid_date} THEN {unknown} "
        f"ELSE {part(8)} END"
    )
