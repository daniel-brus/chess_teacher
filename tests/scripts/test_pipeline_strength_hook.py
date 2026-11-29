"""The user pipeline job scores personal models without failing the job result."""

from __future__ import annotations

from unittest.mock import MagicMock

from chess_teacher.utils.pipeline_utils.pipeline_helpers import PipelineResult


def _install_job(monkeypatch, accounts: list[object]) -> MagicMock:
    from scripts.entrypoints import pipeline

    user = MagicMock()
    user.user_id = "user-1"
    user.get_linked_accounts.return_value = accounts
    monkeypatch.setattr(pipeline, "get_db_client", lambda: MagicMock())
    monkeypatch.setattr(pipeline.User, "fetch_from_db", lambda *_args, **_kwargs: user)
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(pipeline, "log_script_runtime_context", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "invalidate_user_games_and_accounts_cache", lambda _user_id: None)
    aggregated = MagicMock()
    aggregated.latest_successful_run_id = None
    aggregated.result = PipelineResult.SUCCESS
    aggregated.run_ids = ()
    aggregated.error_messages = ()
    monkeypatch.setattr(pipeline, "aggregate_pipeline_run_results", lambda _results: aggregated)
    scored = MagicMock()
    monkeypatch.setattr(pipeline, "run_strength_catchup", scored)
    return scored


def test_user_job_scores_two_models_when_an_account_is_linked(monkeypatch) -> None:
    from scripts.entrypoints.pipeline import main

    scored = _install_job(monkeypatch, [MagicMock(account_id="acct")])
    monkeypatch.setattr("sys.argv", ["pipeline.py", "--user-id", "user-1"])

    assert main() == 0
    scored.assert_called_once_with(user_id="user-1", limit=2)


def test_user_job_skips_scoring_when_no_account_is_linked(monkeypatch) -> None:
    from scripts.entrypoints.pipeline import main

    scored = _install_job(monkeypatch, [])
    monkeypatch.setattr("sys.argv", ["pipeline.py", "--user-id", "user-1"])

    assert main() == 0
    scored.assert_not_called()
