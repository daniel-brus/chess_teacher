"""Unit tests for maintenance.log_triage helpers."""

from __future__ import annotations

import json

import pytest

from chess_teacher.maintenance.log_triage.decide import DecisionInput, decide
from chess_teacher.maintenance.log_triage.ensure_issue import (
    list_open_agent_issues,
    parse_fingerprint,
    relevance_against_signatures,
)
from chess_teacher.maintenance.log_triage.eval_ids import make_eval_id
from chess_teacher.maintenance.log_triage.grace import is_grace_blocked, make_grace_entry
from chess_teacher.maintenance.log_triage.redact import redact_snippet
from chess_teacher.maintenance.log_triage.schemas import (
    StateValidationError,
    empty_global_known,
    empty_source_state,
    validate_source_state,
)
from chess_teacher.maintenance.log_triage.signature import (
    coarse_signature_from_gha,
    coarse_signature_from_log,
)
from chess_teacher.maintenance.log_triage.state_store import (
    find_global_by_signature,
    upsert_global_issue,
)


def test_coarse_signature_stable_across_uuids() -> None:
    base = {
        "logger": "chess_teacher.foo",
        "exc_type": "ValueError",
        "traceback": 'File "/app/src/chess_teacher/foo/bar.py", line 10, in do_x\n  raise ValueError',
        "msg": "failed id=aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    }
    a = coarse_signature_from_log(base, source="s3")
    b = coarse_signature_from_log({**base, "log_id": "other"}, source="s3")
    assert a == b
    assert a.startswith("v1|s3|")
    assert "chess_teacher.foo.bar" in a or "foo.bar" in a


def test_coarse_signature_uses_level_when_exc_type_missing() -> None:
    warning = coarse_signature_from_log(
        {
            "logger": "chess_teacher.utils.pipeline_utils.pipeline_base",
            "level": "WARNING",
            "msg": "[ExtractUserMoves] Source returned no rows.",
        },
        source="s3",
    )
    error = coarse_signature_from_log(
        {
            "logger": "chess_teacher.utils.pipeline_utils.pipeline_base",
            "level": "error",
            "msg": "TrainModel timed out",
        },
        source="s3",
    )
    with_exc = coarse_signature_from_log(
        {
            "logger": "chess_teacher.utils.pipeline_utils.pipeline_base",
            "level": "ERROR",
            "exc_type": "TimeoutError",
            "msg": "TrainModel timed out",
        },
        source="s3",
    )

    assert warning == "v1|s3|chess_teacher.utils.pipeline_utils.pipeline_base|WARNING|pipeline_base"
    assert error == "v1|s3|chess_teacher.utils.pipeline_utils.pipeline_base|ERROR|pipeline_base"
    assert with_exc == (
        "v1|s3|chess_teacher.utils.pipeline_utils.pipeline_base|TimeoutError|pipeline_base"
    )
    assert warning != error


def test_gha_signature() -> None:
    sig = coarse_signature_from_gha(workflow="ci.yml", job="test", step="Run pytest")
    assert sig == "v1|gha|ci.yml|test|Run pytest"


def test_redact_email_and_token() -> None:
    text = "user=a@b.com token=supersecretvalue password=hunter2"
    out = redact_snippet(text)
    assert "a@b.com" not in out
    assert "<email>" in out
    assert "supersecretvalue" not in out


def test_decide_act_and_hold() -> None:
    act = decide(DecisionInput(action="open", confidence=0.8, open_threshold=0.7, acts_so_far=0))
    assert act.decision == "act"
    hold = decide(DecisionInput(action="open", confidence=0.5, open_threshold=0.7))
    assert hold.decision == "hold"
    grace = decide(
        DecisionInput(
            action="reopen",
            confidence=0.95,
            open_threshold=0.7,
            grace_blocked=True,
        )
    )
    assert grace.decision == "hold"
    caps = decide(
        DecisionInput(
            action="open",
            confidence=0.99,
            open_threshold=0.7,
            acts_so_far=5,
            max_acts=5,
        )
    )
    assert caps.decision == "hold"


def test_eval_id_stable() -> None:
    a = make_eval_id(
        run_id="r1",
        signature="v1|s3|a|b|c",
        action="open",
        scan_from="t0",
        scan_to="t1",
    )
    b = make_eval_id(
        run_id="r1",
        signature="v1|s3|a|b|c",
        action="open",
        scan_from="t0",
        scan_to="t1",
    )
    assert a == b
    assert len(a) == 16


def test_validate_empty_state() -> None:
    doc = empty_source_state(source="s3")
    validate_source_state(doc)
    bad = dict(doc)
    bad["source"] = "nope"
    with pytest.raises(StateValidationError):
        validate_source_state(bad)


def test_grace_blocked() -> None:
    entry = make_grace_entry(
        issue=1,
        signature="v1|s3|a|b|c",
        grace_hours=6,
        reason="test",
    )
    blocked = is_grace_blocked([entry], signature="v1|s3|a|b|c")
    assert blocked["blocked"] is True
    clear = is_grace_blocked([entry], signature="other")
    assert clear["blocked"] is False


def test_global_upsert() -> None:
    doc = empty_global_known()
    upsert_global_issue(
        doc,
        issue=7,
        signature="sig",
        status="open",
        source="s3",
        updated_at="2026-01-01T00:00:00Z",
    )
    upsert_global_issue(
        doc,
        issue=7,
        signature="sig",
        status="pr_open",
        source="gha",
        updated_at="2026-01-02T00:00:00Z",
    )
    hit = find_global_by_signature(doc, "sig")
    assert hit is not None
    assert hit["status"] == "pr_open"
    assert set(hit["sources"]) == {"s3", "gha"}


def test_state_roundtrip_json() -> None:
    doc = empty_source_state(source="gha")
    raw = json.dumps(doc)
    loaded = json.loads(raw)
    validate_source_state(loaded)


def test_parse_fingerprint_from_comment_and_markdown() -> None:
    assert parse_fingerprint("<!-- agent-fingerprint: v1|s3|abc -->") == "v1|s3|abc"
    assert parse_fingerprint("**Fingerprint:** `v1|gha|job|step`") == "v1|gha|job|step"
    assert parse_fingerprint("no fingerprint") is None


def test_relevance_against_signatures_buckets() -> None:
    issues = [
        {
            "number": 10,
            "title": "hot",
            "url": "https://x/10",
            "labels": ["from-logs"],
            "body": "<!-- agent-fingerprint: v1|s3|hot -->",
        },
        {
            "number": 11,
            "title": "quiet",
            "url": "https://x/11",
            "labels": ["from-ci"],
            "body": "**Fingerprint:** `v1|gha|quiet`",
        },
        {
            "number": 12,
            "title": "skip",
            "url": "https://x/12",
            "labels": ["from-vps"],
            "body": "missing",
        },
    ]
    buckets = relevance_against_signatures(issues, {"v1|s3|hot"})
    assert [x["number"] for x in buckets["still_hot"]] == [10]
    assert [x["number"] for x in buckets["quiet"]] == [11]
    assert [x["number"] for x in buckets["skipped"]] == [12]


def test_list_open_agent_issues_dedupes_label_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    payloads = {
        "from-logs": [
            {
                "number": 42,
                "title": "Issue",
                "state": "OPEN",
                "url": "https://x/42",
                "labels": [{"name": "from-logs"}],
                "body": "<!-- agent-fingerprint: v1|s3|a -->",
            }
        ],
        "from-ci": [
            {
                "number": 42,
                "title": "Issue",
                "state": "OPEN",
                "url": "https://x/42",
                "labels": [{"name": "from-ci"}],
                "body": "",
            }
        ],
        "from-vps": [],
    }

    def _fake_gh(args: list[str]) -> tuple[int, str, str]:
        label = args[args.index("--label") + 1]
        return 0, json.dumps(payloads[label]), ""

    monkeypatch.setattr("chess_teacher.maintenance.log_triage.ensure_issue._gh", _fake_gh)
    result = list_open_agent_issues()
    assert result["ok"] is True
    issues = result["issues"]
    assert len(issues) == 1
    assert issues[0]["number"] == 42
    assert set(issues[0]["labels"]) == {"from-logs", "from-ci"}
