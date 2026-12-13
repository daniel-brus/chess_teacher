# Stream the nightly log ingest

**Status:** plan. No code yet.

**Branch:** `fix/stream-log-ingest` (from `develop`)

**Last updated:** 2026-12-06

## Problem

The nightly job loads every pending log segment into one Python list, then one Polars frame, and only then inserts. On 6 Dec 2026 that was 16 files and 20,770 lines. The pod was OOM-killed as the next step started. Baseline training runs in that same process, so a fat ingest also leaves the 1500 MB training gate with less free RAM than the host actually has.

Two later steps pull log text again:

- `PromoteWarningErrorLogsStep` anti-joins `raw_logs` on `log_id`, then drops INFO rows in Polars. INFO lines are the bulk of the table, and they still cross the wire.
- `AggregateLogLevelHourlyStep` reads 7 days of `raw_logs` with `columns=None`, so `msg` and `traceback` come along for a query that only needs counts. Hostname is parsed in Python from `source_file`.

Each run also does `SELECT DISTINCT source_file` over the whole 30-day table to decide which closed keys are already loaded.

## Outcome

A segment is inserted and moved to `processed/` before the next file is opened. Hourly counts are computed in SQL from the small columns. The maintenance work exits before baseline training starts, so its allocator does not sit inside the training process.

A bad segment is quarantined and the rest continue. If any segment failed, the maintenance result is a failure after the good files are already stored.

## Changes

| Piece | Where | What |
|---|---|---|
| Per-file load | `LoadRawLogsStep` in `src/chess_teacher/maintenance/pipeline_steps.py` | For each new key: download, transform, insert, move that key to `processed/`. Do not accumulate `records` across files. |
| Already-loaded lookup | `_already_loaded_source_files` | Ask only for the closed keys listed this run (`source_file IN (...)`, chunked), not `SELECT DISTINCT` on the whole table. |
| Promote | `PromoteWarningErrorLogsStep` | Restrict the SQL load to `level IN ('WARNING','ERROR','CRITICAL')` before the anti-join. Keep `FilterWarningErrorLevelsTransformation` as a guard. |
| Level rollup | `AggregateLogLevelHourlyStep` | `GROUP BY` hour, environment, level, logger, and hostname in SQL. Select no `msg` or `traceback`. |
| Exception rollup | `AggregateExceptionHourlyStep` | Same idea on `warning_error_logs`: group in SQL by hour, environment, level, `exc_type`. |
| Process boundary | `scripts/entrypoints/maintenance.py` and `run_nightly_maintenance` | Run `run_maintenance()` in a child process. The parent waits, then starts baseline rounds and strength catch-up. Exiting the child is what returns the ingest RSS to the host. |

Hostname stays derived from the storage key (`parse_closed_log_hostname` in `maintenance/log_paths.py`). The SQL expression must follow that layout (`.../{closed\|processed}/YYYY/MM/DD/{hostname}/file`) and return `unknown` when the path does not match. No new column and no backfill.

`DeleteOldRawLogsStep`, S3 retention, and the training memory gate stay as they are.

## Tests

Extend `tests/maintenance/test_log_pipeline_steps.py` and `tests/maintenance/test_log_hourly_rollups.py`.

- Two segments insert as two saves. After the first save, only the first key is in `processed/`.
- A failing second file is quarantined. The first file stays processed. The step does not raise until the loop finishes, and the result is a failure.
- The already-loaded query is scoped to the keys passed in.
- Promote SQL contains the level filter. An INFO row in the source is not selected.
- The hourly SQL groups the small columns and does not reference `msg` or `traceback`. Hostname cases match `parse_closed_log_hostname`, including a key that is not a closed-log path.
- The entrypoint starts maintenance in a child and does not call `run_baseline_training_pipeline` until that child has exited. Use a fake process, not a real fit.

## Out of scope

Remote TensorFlow or Stockfish, Tailscale, and changing `PIPELINE_MIN_MEM_AVAILABLE_MB`. Those belong on `feature/remote-engine-worker`.
