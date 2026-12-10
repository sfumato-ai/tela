#!/usr/bin/env python3
"""Zero-token GitHub Issue & PR delta poller for tela's autonomous GitHub loop.

Persistent state defaults to ~/.cache/tela/gh_loop_state.json (never writes into
the git working tree). Uses GitHub HTTP ETags (If-None-Match) so NOOP polls cost
zero LLM tokens and zero rate-limit quota.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_REPO = "sfumato-ai/tela"
SELF_AUTHORS = {"FrancescoSaverioZuppichini", "lurenss"}


def default_state_path() -> Path:
    override = os.environ.get("TELA_GH_POLL_STATE")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "tela" / "gh_loop_state.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"repo": DEFAULT_REPO, "etags": {}, "prs": {}, "issues": {}, "last_poll": None}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def gh_api_etag(endpoint: str, etag: str | None) -> tuple[int, str | None, Any]:
    cmd = ["gh", "api", "-i", endpoint]
    if etag:
        cmd.extend(["-H", f"If-None-Match: {etag}"])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    raw = proc.stdout
    sep = "\r\n\r\n" if "\r\n\r\n" in raw else "\n\n"
    if sep not in raw:
        if "304" in raw or "304" in proc.stderr:
            return 304, etag, None
        raise RuntimeError(f"gh api failed ({proc.returncode}): {proc.stderr.strip() or raw[:300]}")
    head, body = raw.split(sep, 1)
    lines = head.splitlines()
    parts = lines[0].split() if lines else []
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else (0 if proc.returncode else 200)
    new_etag = etag
    for line in lines[1:]:
        if line.lower().startswith("etag:"):
            new_etag = line.split(":", 1)[1].strip()
            break
    if status == 304:
        return 304, new_etag, None
    if status >= 400 or proc.returncode != 0:
        raise RuntimeError(f"gh api {endpoint} -> HTTP {status}: {body[:300]} {proc.stderr[:200]}")
    return status, new_etag, json.loads(body) if body.strip() else []


def fetch_latest_comment(repo: str, number: int) -> dict[str, Any] | None:
    cmd = [
        "gh", "api",
        f"repos/{repo}/issues/{number}/comments?per_page=100",
        "--jq", "if length > 0 then .[-1] | {id, author: .user.login, created_at, body} else null end",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout.strip()
    if proc.returncode != 0 or not out or out == "null":
        return None
    return json.loads(out)


def fetch_pr_checks(repo: str, sha: str) -> str:
    cmd = [
        "gh", "api",
        f"repos/{repo}/commits/{sha}/check-runs?per_page=50",
        "--jq", "[.check_runs[] | {status, conclusion}]",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return "unknown"
    runs = json.loads(proc.stdout)
    ok = sum(1 for r in runs if r.get("conclusion") == "success")
    fail = sum(1 for r in runs if r.get("conclusion") in ("failure", "timed_out", "cancelled"))
    pend = sum(1 for r in runs if r.get("status") != "completed")
    return f"{ok}ok/{fail}fail/{pend}pend"


def clip(text: str | None, limit: int) -> str:
    if not text:
        return ""
    s = " ".join(text.strip().split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def is_new_external_comment(last_c: dict[str, Any] | None, prev: dict[str, Any]) -> bool:
    if not last_c or last_c.get("author") in SELF_AUTHORS:
        return False
    if last_c.get("id") == prev.get("last_comment_id"):
        return False
    triaged_at = prev.get("triaged_at", "")
    if triaged_at and last_c.get("created_at", "") <= triaged_at:
        return False
    return True


def cmd_init(args: argparse.Namespace) -> int:
    repo = args.repo
    state = load_state(args.state)
    state["repo"] = repo
    state["etags"] = {}
    state["prs"] = {}
    state["issues"] = {}

    _, pr_etag, prs = gh_api_etag(f"repos/{repo}/pulls?state=open&per_page=50", None)
    _, iss_etag, items = gh_api_etag(
        f"repos/{repo}/issues?state=open&sort=updated&direction=desc&per_page=50", None
    )
    state["etags"]["prs"] = pr_etag
    state["etags"]["issues"] = iss_etag
    now = now_iso()

    item_by_num = {str(it["number"]): it for it in items}
    for pr in prs:
        num = str(pr["number"])
        sha = pr["head"]["sha"]
        it = item_by_num.get(num, {})
        state["prs"][num] = {
            "title": pr["title"],
            "author": pr["user"]["login"],
            "draft": bool(pr.get("draft")),
            "head_sha": sha,
            "updated_at": pr["updated_at"],
            "comment_count": int(it.get("comments", 0)),
            "last_comment_id": 0,
            "reviewed_sha": sha if pr["user"]["login"] in SELF_AUTHORS else "",
            "status": "ongoing",
            "ci": "",
            "note": "seeded at init",
            "triaged_at": now,
        }

    for it in items:
        if "pull_request" in it:
            continue
        num = str(it["number"])
        state["issues"][num] = {
            "title": it["title"],
            "author": it["user"]["login"],
            "state": it.get("state", "open"),
            "labels": [lb["name"] for lb in it.get("labels", [])],
            "updated_at": it["updated_at"],
            "comment_count": int(it.get("comments", 0)),
            "last_comment_id": 0,
            "status": "ongoing",
            "summary": "seeded at init",
            "triaged_at": now,
        }

    state["last_poll"] = now
    save_state(args.state, state)
    print(f"INITIALIZED {args.state} for {repo}: {len(state['prs'])} open PRs, {len(state['issues'])} open issues")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    state = load_state(args.state)
    repo = args.repo or state.get("repo", DEFAULT_REPO)
    etags = state.setdefault("etags", {})

    pr_status, new_pr_etag, prs = gh_api_etag(
        f"repos/{repo}/pulls?state=open&per_page=50", etags.get("prs")
    )
    iss_status, new_iss_etag, items = gh_api_etag(
        f"repos/{repo}/issues?state=open&sort=updated&direction=desc&per_page=50", etags.get("issues")
    )

    delta_prs: list[dict[str, Any]] = []
    delta_issues: list[dict[str, Any]] = []
    item_by_num = {str(it["number"]): it for it in (items or [])}
    noop_pr_sync: list[tuple[str, dict[str, Any]]] = []
    noop_iss_sync: list[tuple[str, dict[str, Any]]] = []

    if pr_status != 304 and prs is not None:
        for pr in prs:
            num = str(pr["number"])
            prev = state["prs"].get(num)
            if prev and prev.get("status") == "ignored":
                continue
            sha = pr["head"]["sha"]
            c_count = int(item_by_num.get(num, {}).get("comments", prev.get("comment_count", 0) if prev else 0))
            events: list[str] = []
            last_c: dict[str, Any] | None = None
            if prev is None:
                events.append("new_pr")
            else:
                if sha != prev.get("head_sha"):
                    events.append("new_commits")
                if bool(pr.get("draft")) != bool(prev.get("draft")):
                    events.append("draft_changed")
                if not events and (
                    c_count != int(prev.get("comment_count", 0))
                    or pr["updated_at"] != prev.get("updated_at")
                ):
                    last_c = fetch_latest_comment(repo, pr["number"])
                    if is_new_external_comment(last_c, prev):
                        events.append("new_comment")
                    else:
                        noop_pr_sync.append((num, {
                            "updated_at": pr["updated_at"],
                            "comment_count": c_count,
                            "last_comment_id": last_c["id"] if last_c else prev.get("last_comment_id", 0),
                        }))
            if events:
                if last_c is None:
                    last_c = fetch_latest_comment(repo, pr["number"])
                delta_prs.append({
                    "number": pr["number"],
                    "events": events,
                    "title": pr["title"],
                    "author": pr["user"]["login"],
                    "draft": bool(pr.get("draft")),
                    "base": pr["base"]["ref"],
                    "head": pr["head"]["ref"],
                    "head_sha": sha,
                    "comment_count": c_count,
                    "prev_status": prev.get("status") if prev else "new",
                    "reviewed_sha": prev.get("reviewed_sha", "") if prev else "",
                    "needs_general_review": (
                        not pr.get("draft")
                        and pr["user"]["login"] not in SELF_AUTHORS
                        and sha != (prev.get("reviewed_sha", "") if prev else "")
                    ),
                    "ci": fetch_pr_checks(repo, sha),
                    "updated_at": pr["updated_at"],
                    "body_excerpt": clip(pr.get("body"), args.max_chars),
                    "last_comment": (
                        {
                            "id": last_c["id"],
                            "author": last_c["author"],
                            "created_at": last_c["created_at"],
                            "excerpt": clip(last_c["body"], args.max_chars),
                        }
                        if last_c
                        else None
                    ),
                })

    if iss_status != 304 and items is not None:
        for it in items:
            if "pull_request" in it:
                continue
            num = str(it["number"])
            prev = state["issues"].get(num)
            if prev and prev.get("status") == "ignored":
                continue
            c_count = int(it.get("comments", 0))
            labels = [lb["name"] for lb in it.get("labels", [])]
            events = []
            last_c = None
            if prev is None:
                events.append("new_issue")
                if c_count > 0:
                    last_c = fetch_latest_comment(repo, it["number"])
            elif c_count != int(prev.get("comment_count", 0)) or it["updated_at"] != prev.get("updated_at"):
                last_c = fetch_latest_comment(repo, it["number"]) if c_count > 0 else None
                if is_new_external_comment(last_c, prev):
                    events.append("new_comment")
                elif (
                    last_c is None
                    and it["updated_at"] != prev.get("updated_at")
                    and it["user"]["login"] not in SELF_AUTHORS
                    and it["updated_at"] > prev.get("triaged_at", "")
                ):
                    events.append("issue_edited")
                else:
                    noop_iss_sync.append((num, {
                        "updated_at": it["updated_at"],
                        "comment_count": c_count,
                        "last_comment_id": last_c["id"] if last_c else prev.get("last_comment_id", 0),
                        "state": it.get("state", "open"),
                        "labels": labels,
                    }))
            if events:
                delta_issues.append({
                    "number": it["number"],
                    "events": events,
                    "title": it["title"],
                    "author": it["user"]["login"],
                    "state": it.get("state", "open"),
                    "labels": labels,
                    "prev_status": prev.get("status") if prev else "new",
                    "prev_summary": prev.get("summary", "") if prev else "",
                    "comment_count": c_count,
                    "updated_at": it["updated_at"],
                    "body_excerpt": clip(it.get("body"), args.max_chars),
                    "last_comment": (
                        {
                            "id": last_c["id"],
                            "author": last_c["author"],
                            "created_at": last_c["created_at"],
                            "excerpt": clip(last_c["body"], args.max_chars),
                        }
                        if last_c
                        else None
                    ),
                })

    state["last_poll"] = now_iso()
    if not delta_prs and not delta_issues:
        for num, patch in noop_pr_sync:
            state["prs"].setdefault(num, {}).update(patch)
        for num, patch in noop_iss_sync:
            state["issues"].setdefault(num, {}).update(patch)
        etags["prs"] = new_pr_etag
        etags["issues"] = new_iss_etag
        save_state(args.state, state)
        print("NOOP")
        return 0

    out = {
        "repo": repo,
        "polled_at": state["last_poll"],
        "prs": delta_prs,
        "issues": delta_issues,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 10 if args.exit_code else 0


def cmd_mark_pr(args: argparse.Namespace) -> int:
    state = load_state(args.state)
    num = str(args.number)
    rec = state["prs"].setdefault(num, {})
    if args.sha:
        rec["head_sha"] = args.sha
    if args.reviewed_sha is not None:
        rec["reviewed_sha"] = args.reviewed_sha
    elif args.sha and args.status in ("reviewed", "ready_to_merge", "waiting_author"):
        rec["reviewed_sha"] = args.sha
    if args.status:
        rec["status"] = args.status
    if args.comment_count is not None:
        rec["comment_count"] = args.comment_count
    if args.updated_at:
        rec["updated_at"] = args.updated_at
    if args.ci:
        rec["ci"] = args.ci
    if args.note:
        rec["note"] = args.note
    if args.title:
        rec["title"] = args.title
    if args.author:
        rec["author"] = args.author
    rec["triaged_at"] = now_iso()
    save_state(args.state, state)
    print(f"MARKED PR #{num}: status={rec.get('status')} sha={rec.get('head_sha', '')[:7]}")
    return 0


def cmd_ignore_pr(args: argparse.Namespace) -> int:
    state = load_state(args.state)
    num = str(args.number)
    rec = state["prs"].setdefault(num, {})
    rec["status"] = "ignored"
    if args.note:
        rec["note"] = args.note
    rec["triaged_at"] = now_iso()
    save_state(args.state, state)
    print(f"IGNORED PR #{num}: {rec.get('note', 'parked')}")
    return 0


def cmd_mark_issue(args: argparse.Namespace) -> int:
    state = load_state(args.state)
    num = str(args.number)
    rec = state["issues"].setdefault(num, {})
    if args.status:
        rec["status"] = args.status
    if args.summary:
        rec["summary"] = args.summary
    if args.comment_count is not None:
        rec["comment_count"] = args.comment_count
    if args.last_comment_id is not None:
        rec["last_comment_id"] = args.last_comment_id
    if args.updated_at:
        rec["updated_at"] = args.updated_at
    if args.state_label:
        rec["state"] = args.state_label
    if args.labels is not None:
        rec["labels"] = [s.strip() for s in args.labels.split(",") if s.strip()]
    if args.title:
        rec["title"] = args.title
    if args.author:
        rec["author"] = args.author
    rec["triaged_at"] = now_iso()
    save_state(args.state, state)
    print(f"MARKED ISSUE #{num}: status={rec.get('status')}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = load_state(args.state)
    print(f"State: {args.state} | Repo: {state.get('repo')} | Last poll: {state.get('last_poll')}")
    print(f"Tracked PRs ({len(state.get('prs', {}))}):")
    for num, r in sorted(state.get("prs", {}).items(), key=lambda kv: int(kv[0]), reverse=True):
        print(
            f"  PR #{int(num):3d} [{r.get('status', '?'):14s}] "
            f"sha={r.get('head_sha', '')[:7]:7s} rev={r.get('reviewed_sha', '')[:7]:7s} "
            f"cmts={r.get('comment_count', 0):2d} | {r.get('author', '?'):16s} | {r.get('title', '')[:56]}"
        )
    print(f"Tracked Issues ({len(state.get('issues', {}))}):")
    for num, r in sorted(state.get("issues", {}).items(), key=lambda kv: int(kv[0]), reverse=True)[:25]:
        lbs = ",".join(r.get("labels", []))[:24]
        print(
            f"  #{int(num):3d}    [{r.get('status', '?'):14s}] "
            f"cmts={r.get('comment_count', 0):2d} [{lbs:24s}] | {r.get('author', '?'):16s} | {r.get('title', '')[:48]}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token GitHub Issue & PR delta poller.")
    ap.add_argument("--state", type=Path, default=default_state_path(), help="Path to state JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Seed state from current open PRs and issues")
    p_init.add_argument("--repo", default=DEFAULT_REPO)
    p_init.set_defaults(fn=cmd_init)

    p_chk = sub.add_parser("check", help="ETag-cached delta poll (prints NOOP or compact JSON)")
    p_chk.add_argument("--repo", default=None)
    p_chk.add_argument("--exit-code", action="store_true", help="Exit 0 on NOOP, 10 when changes exist")
    p_chk.add_argument("--max-chars", type=int, default=600)
    p_chk.set_defaults(fn=cmd_check)

    p_mp = sub.add_parser("mark-pr", help="Update persistent tracking for a PR")
    p_mp.add_argument("number", type=int)
    p_mp.add_argument("--sha", default=None, help="Current head SHA (also sets reviewed_sha on reviewed status)")
    p_mp.add_argument("--reviewed-sha", default=None)
    p_mp.add_argument(
        "--status",
        choices=["new", "ongoing", "reviewed", "waiting_author", "ready_to_merge", "ignored"],
    )
    p_mp.add_argument("--comment-count", type=int, default=None)
    p_mp.add_argument("--updated-at", default=None)
    p_mp.add_argument("--ci", default=None)
    p_mp.add_argument("--note", default=None)
    p_mp.add_argument("--title", default=None)
    p_mp.add_argument("--author", default=None)
    p_mp.set_defaults(fn=cmd_mark_pr)

    p_ip = sub.add_parser("ignore-pr", help="Ignore/park a PR so future polls burn 0 tokens")
    p_ip.add_argument("number", type=int)
    p_ip.add_argument("--note", default=None)
    p_ip.set_defaults(fn=cmd_ignore_pr)

    p_mi = sub.add_parser("mark-issue", help="Update persistent tracking for an issue")
    p_mi.add_argument("number", type=int)
    p_mi.add_argument(
        "--status",
        choices=["new", "ongoing", "needs_human", "waiting_user", "resolved", "ignored"],
    )
    p_mi.add_argument("--summary", default=None)
    p_mi.add_argument("--comment-count", type=int, default=None)
    p_mi.add_argument("--last-comment-id", type=int, default=None)
    p_mi.add_argument("--updated-at", default=None)
    p_mi.add_argument("--state", dest="state_label", choices=["open", "closed"], default=None)
    p_mi.add_argument("--labels", default=None, help="Comma-separated label names")
    p_mi.add_argument("--title", default=None)
    p_mi.add_argument("--author", default=None)
    p_mi.set_defaults(fn=cmd_mark_issue)

    p_st = sub.add_parser("status", help="Show tracked PRs and issues")
    p_st.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
