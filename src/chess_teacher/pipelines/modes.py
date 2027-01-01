"""Shared pipeline run modes and per-pipeline configuration helpers."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from chess_teacher.utils.db.client import MergeStrategy

StorageFolder = Literal["ingested", "failed", "processed"]


class PipelineMode(StrEnum):
    INCREMENTAL = "incremental"
    RETRY = "retry"
    REPROCESS = "reprocess"
    # Disabled: the full_sync delete is not safely scoped per account or across batches.
    FULL_RELOAD = "full_reload"


PIPELINE_MODES = tuple(mode for mode in PipelineMode if mode != PipelineMode.FULL_RELOAD)


def ensure_mode_enabled(mode: PipelineMode) -> None:
    """Reject modes that are defined but not safe to run."""
    if mode == PipelineMode.FULL_RELOAD:
        raise ValueError(
            f"Pipeline mode {PipelineMode.FULL_RELOAD.value!r} is disabled; "
            f"use {PipelineMode.REPROCESS.value!r} instead."
        )


def preprocessing_transform_config(
    mode: PipelineMode,
    *,
    incremental_on: str,
) -> tuple[str | None, MergeStrategy]:
    """
    Map a pipeline run mode to incremental-filter and target-write settings.

    - incremental / retry: upsert + skip rows already in target (``on=incremental_on``)
    - reprocess: upsert + no incremental filter (``on=None``); steps prune stale rows
    """
    ensure_mode_enabled(mode)
    if mode in (PipelineMode.INCREMENTAL, PipelineMode.RETRY):
        return incremental_on, MergeStrategy.upsert()
    return None, MergeStrategy.upsert()


def ingestion_load_source_folders(mode: PipelineMode) -> tuple[StorageFolder, ...]:
    """Return storage folders to scan when loading ingested JSONL into the database."""
    ensure_mode_enabled(mode)
    if mode == PipelineMode.INCREMENTAL:
        return ("ingested",)
    if mode == PipelineMode.RETRY:
        return ("ingested", "failed")
    return ("ingested", "failed", "processed")


def ingestion_load_merge_strategy(mode: PipelineMode) -> MergeStrategy:
    """Return the merge strategy for loading raw games from storage."""
    ensure_mode_enabled(mode)
    return MergeStrategy.upsert()
