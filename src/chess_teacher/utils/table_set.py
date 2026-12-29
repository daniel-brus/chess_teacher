"""Which game tables a pipeline run reads and writes.

The default is the live tables. A dump baseline run switches the process to the
``baseline_dump`` copies, then restores the live tables afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from typing import Any

from chess_teacher.utils.metadata_utils import TableMetadata

_DUMP_METADATA = (
    Path(__file__).resolve().parents[1] / "pipelines" / "baseline_dump" / "metadata.yml"
)

_LIVE_KEYS = frozenset({
    "accounts",
    "raw_games",
    "games",
    "moves",
    "move_characteristics",
    "game_split_assignments",
})

_use_dump_tables: ContextVar[bool] = ContextVar("use_dump_tables", default=False)


def dump_tables_active() -> bool:
    return _use_dump_tables.get()


def live_metadata(data_class: Any) -> TableMetadata:
    return TableMetadata(key=data_class.get_key(), yaml_path=data_class.get_yaml_path())


def metadata_for(data_class: Any) -> TableMetadata:
    """Return the live metadata, or the dump copy when a dump run is active."""
    live = live_metadata(data_class)
    key = data_class.get_key()
    if key not in _LIVE_KEYS or not dump_tables_active():
        return live
    return TableMetadata(key=key, yaml_path=_DUMP_METADATA)


@contextmanager
def using_dump_tables() -> Iterator[None]:
    token = _use_dump_tables.set(True)
    try:
        yield
    finally:
        _use_dump_tables.reset(token)
