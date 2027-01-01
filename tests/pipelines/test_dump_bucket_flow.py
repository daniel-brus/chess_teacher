"""Sequential buckets and cleanup of a trained bucket's data."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from chess_teacher.pipelines.baseline_dump import cleanup, job, pipeline
from chess_teacher.pipelines.preprocessing.games import Game
from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult


def _result(result: PipelineResult = PipelineResult.SUCCESS) -> SimpleNamespace:
    return SimpleNamespace(result=result, error_messages=["boom"])


def test_each_bucket_finishes_before_the_next_is_sampled(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, str]] = []

    def sample(*, month, chains, seed, records_cap):
        assert len(chains) == 1
        events.append(("sample", chains[0][1]))
        return _result(), MagicMock()

    def run(_db, **kwargs):
        events.append(("run", kwargs["bucket"]))
        return MagicMock()

    monkeypatch.setattr(job, "get_db_client", MagicMock)
    monkeypatch.setattr(job, "run_dump_sample_pipeline", sample)
    monkeypatch.setattr(job, "sample_chain_games", lambda *_a, **_k: 5)
    monkeypatch.setattr(job, "run_dump_bucket_pipeline", run)
    results = job.run_dump_baseline_job(month="2026-11", output_dir=Path("out"), speed="blitz")
    assert len(results) > 1
    for index in range(0, len(events), 2):
        (first, bucket), second = events[index], events[index + 1]
        assert first == "sample"
        assert second == ("run", bucket)


@pytest.fixture
def flow(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(
        pending=20,
        preprocess=_result(),
        train=_result(),
        cleaned=[],
        bulk=None,
        early=False,
    )

    class _Scheme:
        min_new_moves = 1
        pipeline_name = "dump"

        def __init__(self, **kwargs) -> None:
            self.account_id = kwargs["account_id"]

        def plan_round(self, _db, **_kwargs) -> None:
            pass

        def finished_early(self) -> bool:
            return state.early

        def count_pending(self, _db) -> int:
            return state.pending

    def preprocess(*_args, **kwargs):
        state.bulk = kwargs["bulk_eval"]
        return state.preprocess

    def train(*_args, **_kwargs):
        if state.train.result == PipelineResult.SUCCESS:
            state.pending -= 10
        return state.train

    loader = MagicMock()
    loader.run.return_value = _result()
    monkeypatch.setattr(
        pipeline, "ensure_dump_account", lambda *_a, **_k: SimpleNamespace(account_id="acct")
    )
    monkeypatch.setattr(pipeline, "build_dump_load_pipeline", lambda **_k: loader)
    monkeypatch.setattr(pipeline, "run_preprocessing_pipeline", preprocess)
    monkeypatch.setattr(pipeline, "run_training_scheme_pipeline", train)
    monkeypatch.setattr(pipeline, "DumpBaselineTraining", _Scheme)
    monkeypatch.setattr(pipeline, "DumpBucketBaseline", MagicMock())
    monkeypatch.setattr(pipeline, "get_db_client", MagicMock)
    monkeypatch.setattr(
        pipeline, "cleanup_dump_bucket", lambda _db, account: state.cleaned.append(account)
    )
    return state


def _run(**kwargs):
    return pipeline.run_dump_bucket_pipeline(
        MagicMock(), speed="blitz", bucket="1300_1600", games=5, output_dir=Path("out"), **kwargs
    )


@pytest.mark.parametrize("max_rounds", [2, 10])
def test_data_is_cleaned_after_the_queue_is_empty(flow, max_rounds: int) -> None:
    assert _run(max_rounds=max_rounds).rounds == 2
    assert flow.bulk is True
    assert flow.cleaned == ["acct"]


def test_data_is_cleaned_after_a_plateau(flow) -> None:
    flow.early = True
    assert _run().rounds == 1
    assert flow.cleaned == ["acct"]


def test_data_stays_when_training_is_cut_short_or_skipped(flow) -> None:
    assert _run(max_rounds=1).rounds == 1
    _run(train=False)
    assert flow.cleaned == []


@pytest.mark.parametrize("stage", ["preprocess", "train"])
def test_data_stays_when_a_stage_fails(flow, stage: str) -> None:
    setattr(flow, stage, _result(PipelineResult.PARTIAL))
    with pytest.raises(RuntimeError, match="failed"):
        _run()
    assert flow.cleaned == []


def test_cleanup_only_touches_this_accounts_dump_data() -> None:
    db = MagicMock()
    db.table_exists.return_value = True
    storage = MagicMock()
    storage.list_keys.side_effect = lambda prefix: [f"{prefix}/a.jsonl"]
    cleanup.cleanup_dump_bucket(db, "acct", storage=storage)

    calls = [call.args for call in db.delete_where.call_args_list]
    assert [table.table_name for table, _ in calls] == [
        "game_split_assignments",
        "move_characteristics",
        "moves",
        "raw_games",
        "games",
    ]
    for table, where in calls:
        assert table.schema_name == "baseline_dump"
        assert "\"account_id\" = 'acct'" in where
    for call in db.engine.execute_statements.call_args_list:
        assert 'TRUNCATE TABLE "baseline_dump".' in call.args[0][0]
    assert [call.args[0] for call in storage.delete_keys.call_args_list] == [
        ["ingested/acct/a.jsonl"],
        ["failed/acct/a.jsonl"],
        ["processed/acct/a.jsonl"],
    ]


def test_cleanup_refuses_live_tables() -> None:
    with pytest.raises(ValueError, match="refusing"):
        cleanup._dump_table(Game.get_metadata())
