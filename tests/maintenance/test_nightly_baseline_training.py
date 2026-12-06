"""Nightly maintenance runs platform baseline training after log cleanup."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from chess_teacher.maintenance.main import (
    _maintenance_child_main,
    run_nightly_maintenance,
)
from chess_teacher.utils.pipeline_utils.pipeline_helpers import (
    PipelineResult,
    PipelineRunResult,
)
from scripts.entrypoints.maintenance import main


def _run_result(name: str, result: PipelineResult = PipelineResult.SUCCESS) -> PipelineRunResult:
    now = datetime(2026, 12, 6, tzinfo=UTC)
    return PipelineRunResult(
        run_id=name,
        name=name,
        user_id=None,
        account_id=None,
        result=result,
        started_at=now,
        finished_at=now,
    )


class _FakeMaintenanceProcess:
    """In-process stand-in. The child target runs on join, which is when it exits."""

    def __init__(self, target, args) -> None:
        self._target = target
        self._args = args
        self.exitcode: int | None = None
        self.events: list[str] = []

    def start(self) -> None:
        self.events.append("start")

    def join(self, timeout: float | None = None) -> None:
        del timeout
        self.events.append("join")
        self._target(*self._args)
        self.exitcode = 0
        self.events.append("exited")


def _install_fake_process(monkeypatch, events: list[str]) -> None:
    def factory(_ctx, queue):
        process = _FakeMaintenanceProcess(_maintenance_child_main, (queue,))
        process.events = events
        return process

    monkeypatch.setattr("chess_teacher.maintenance.main._new_maintenance_process", factory)


def test_nightly_maintenance_trains_and_promotes_the_baseline(monkeypatch) -> None:
    maintenance = _run_result("maintenance")
    training = _run_result("training")
    monkeypatch.setattr(
        "chess_teacher.maintenance.main.run_maintenance",
        lambda: maintenance,
    )

    def train(*, promote: bool) -> PipelineRunResult:
        assert promote is True
        return training

    monkeypatch.setattr(
        "chess_teacher.maintenance.main.run_baseline_training_pipeline",
        train,
    )
    scored = MagicMock()
    monkeypatch.setattr("chess_teacher.maintenance.main.run_strength_catchup", scored)
    _install_fake_process(monkeypatch, [])

    assert run_nightly_maintenance() == (maintenance, (training,))
    scored.assert_called_once_with(user_id=None, limit=3)


def test_entrypoint_trains_only_after_maintenance_child_exits(monkeypatch) -> None:
    events: list[str] = []
    maintenance = _run_result("maintenance")
    training = _run_result("baseline")
    monkeypatch.setattr(
        "chess_teacher.maintenance.main.run_maintenance",
        lambda: maintenance,
    )
    _install_fake_process(monkeypatch, events)

    def train(*, promote: bool) -> PipelineRunResult:
        assert promote is True
        assert events[-1] == "exited"
        events.append("train")
        return training

    monkeypatch.setattr(
        "chess_teacher.maintenance.main.run_baseline_training_pipeline",
        train,
    )
    monkeypatch.setattr("chess_teacher.maintenance.main.run_strength_catchup", MagicMock())

    assert main() == 0
    assert events == ["start", "join", "exited", "train"]
