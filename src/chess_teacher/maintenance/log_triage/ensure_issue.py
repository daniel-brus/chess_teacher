"""Create / comment / reopen GitHub issues via ``gh`` (optional dry-run)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any

from chess_teacher.maintenance.log_triage.constants import AGENT_SOURCE_LABELS

_FINGERPRINT_PATTERNS = (
    re.compile(r"agent-fingerprint:\s*([^\s>]+)", re.IGNORECASE),
    re.compile(r"\*\*Fingerprint:\*\*\s*`([^`]+)`", re.IGNORECASE),
)


def _gh(args: list[str]) -> tuple[int, str, str]:
    gh = shutil.which("gh")
    if gh is None:
        return 127, "", "gh CLI not found on PATH"
    result = subprocess.run(
        [gh, *args],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout or "", result.stderr or ""


def find_issues_by_signature(
    signature: str,
    *,
    lookback_days: int = 60,
    include_closed: bool = True,
) -> dict[str, Any]:
    """Search issues whose body contains the fingerprint marker."""
    marker = f"agent-fingerprint: {signature}"
    # GitHub search is imperfect for body HTML comments; also search visible field.
    queries = [
        f'repo:{{REPO}} in:body "{signature}"',
    ]
    # Caller may not know repo — use gh default repo from cwd.
    search_q = f'in:body "{signature}"'
    if not include_closed:
        search_q += " is:open"
    else:
        search_q += f" created:>={_lookback_date(lookback_days)}"

    code, out, err = _gh([
        "issue",
        "list",
        "--search",
        search_q,
        "--json",
        "number,title,state,url,labels,body",
        "--limit",
        "20",
    ])
    if code != 0:
        return {"ok": False, "error": err.strip() or out.strip(), "issues": [], "marker": marker}
    try:
        issues = json.loads(out) if out.strip() else []
    except json.JSONDecodeError:
        return {"ok": False, "error": "invalid gh json", "issues": [], "raw": out}
    matched = []
    for issue in issues:
        body = issue.get("body") or ""
        if signature in body:
            matched.append(issue)
    return {"ok": True, "issues": matched, "marker": marker, "queries": queries}


def parse_fingerprint(body: str) -> str | None:
    """Extract triage fingerprint from issue body markup."""
    if not body:
        return None
    for pattern in _FINGERPRINT_PATTERNS:
        match = pattern.search(body)
        if match:
            return match.group(1).strip()
    return None


def list_open_agent_issues() -> dict[str, Any]:
    """List open agent-sourced issues (from-logs/from-ci/from-vps), de-duped."""
    deduped: dict[int, dict[str, Any]] = {}
    for label in AGENT_SOURCE_LABELS:
        code, out, err = _gh([
            "issue",
            "list",
            "--state",
            "open",
            "--label",
            label,
            "--json",
            "number,title,state,url,labels,body",
            "--limit",
            "200",
        ])
        if code != 0:
            return {"ok": False, "error": err.strip() or out.strip(), "issues": []}
        try:
            issues = json.loads(out) if out.strip() else []
        except json.JSONDecodeError:
            return {"ok": False, "error": "invalid gh json", "raw": out, "issues": []}
        for issue in issues:
            number = issue.get("number")
            if not isinstance(number, int):
                continue
            labels = [
                str(x.get("name")) for x in (issue.get("labels") or []) if isinstance(x, dict)
            ]
            existing = deduped.get(number)
            if existing is None:
                deduped[number] = {
                    "number": number,
                    "title": str(issue.get("title") or ""),
                    "state": str(issue.get("state") or ""),
                    "url": str(issue.get("url") or ""),
                    "labels": sorted({name for name in labels if name}),
                    "body": str(issue.get("body") or ""),
                }
                continue
            merged = set(existing.get("labels") or [])
            merged.update(name for name in labels if name)
            existing["labels"] = sorted(merged)
            if not existing.get("body"):
                existing["body"] = str(issue.get("body") or "")
    ordered = sorted(deduped.values(), key=lambda x: int(x.get("number", 0)))
    return {"ok": True, "issues": ordered}


def relevance_against_signatures(
    issues: list[dict[str, Any]],
    signatures: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Partition issues into still_hot / quiet / skipped by fingerprint match."""
    still_hot: list[dict[str, Any]] = []
    quiet: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for issue in issues:
        body = str(issue.get("body") or "")
        signature = parse_fingerprint(body)
        row = {
            "number": issue.get("number"),
            "title": issue.get("title"),
            "url": issue.get("url"),
            "labels": issue.get("labels") or [],
            "signature": signature,
        }
        if not signature:
            skipped.append({**row, "reason": "missing_fingerprint"})
            continue
        if signature in signatures:
            still_hot.append(row)
        else:
            quiet.append(row)
    return {"still_hot": still_hot, "quiet": quiet, "skipped": skipped}


def _lookback_date(days: int) -> str:
    from datetime import UTC, datetime, timedelta

    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")


def build_issue_body(
    *,
    signature: str,
    title_hint: str,
    rationale: str,
    eval_id: str,
    provenance: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> str:
    evidence_lines = []
    for item in evidence[:5]:
        evidence_lines.append(f"- `{item.get('ref')}` @ `{item.get('ts')}`: {item.get('snippet')}")
    evid = "\n".join(evidence_lines) if evidence_lines else "_none_"
    return "\n".join([
        f"<!-- agent-fingerprint: {signature} -->",
        f"**Fingerprint:** `{signature}`",
        f"**Eval:** `{eval_id}`",
        f"**Triage:** `{provenance.get('triage_git_branch')}@"
        f"{str(provenance.get('triage_git_sha') or '')[:7]}`",
        f"**Observed:** `{provenance.get('observed_ref')}`",
        "",
        "## Summary",
        title_hint,
        "",
        "## Rationale",
        rationale,
        "",
        "## Evidence",
        evid,
    ])


def ensure_issue(
    *,
    action: str,
    signature: str,
    title: str,
    body: str,
    labels: list[str],
    existing_issue: int | None = None,
    comment: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create, comment, or reopen an issue. ``action``: create|comment|reopen."""
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "action": action,
            "signature": signature,
            "title": title,
            "labels": labels,
            "existing_issue": existing_issue,
            "comment": comment,
            "body_preview": body[:500],
        }

    if action == "create":
        args = ["issue", "create", "--title", title, "--body", body]
        for label in labels:
            args.extend(["--label", label])
        code, out, err = _gh(args)
        if code != 0:
            return {"ok": False, "error": err.strip() or out.strip(), "action": action}
        return {"ok": True, "action": action, "url": out.strip()}

    if existing_issue is None:
        return {"ok": False, "error": "existing_issue required", "action": action}

    if action == "reopen":
        code, out, err = _gh(["issue", "reopen", str(existing_issue)])
        if code != 0:
            return {"ok": False, "error": err.strip() or out.strip(), "action": action}
        for label in labels:
            _gh(["issue", "edit", str(existing_issue), "--add-label", label])
        if comment:
            _gh(["issue", "comment", str(existing_issue), "--body", comment])
        return {"ok": True, "action": action, "issue": existing_issue, "stdout": out.strip()}

    if action == "comment":
        code, out, err = _gh(["issue", "comment", str(existing_issue), "--body", comment or body])
        if code != 0:
            return {"ok": False, "error": err.strip() or out.strip(), "action": action}
        return {"ok": True, "action": action, "issue": existing_issue, "stdout": out.strip()}

    return {"ok": False, "error": f"unknown action {action}", "action": action}
