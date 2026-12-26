"""
Watch for Claude re-reading a file it already has in context.

The PreToolUse hook remembers each Read (path, range, file mtime and size).
Three modes, switched with `agent-history reread-guard observe|on|off`:

- observe (default): never blocks. Logs each Read as "allow" or "would_deny",
  so the log shows what blocking would save before anything is blocked.
- on: denies a repeat of the same range of an unchanged file and says when it
  was read. Repeating the Read lets it through, for when the earlier output
  really is gone from context.
- off: does nothing.

Measured on real history, about 6% of Reads repeat the exact same range with
no edit or compaction in between. Compaction clears the per-session memory
(PreCompact calls reset); the log is kept.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .model import agent_home

MODES = ("observe", "on", "off")


def _mode_file() -> Path:
    return agent_home() / "reread-guard-mode"


def _log_file() -> Path:
    return agent_home() / "reread-guard.jsonl"


def mode() -> str:
    try:
        text = _mode_file().read_text(encoding="utf-8").strip()
    except OSError:
        return "observe"
    return text if text in MODES else "observe"


def set_mode(new: str) -> str:
    """The switch: a small file, so it takes effect on the next Read without touching agent settings."""
    path = _mode_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new, encoding="utf-8")
    return status()


def status() -> str:
    """The mode, plus what the log has counted so far (numbers only)."""
    counts: Counter = Counter()
    repeat_bytes = 0
    try:
        lines = _log_file().read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        counts[entry.get("o")] += 1
        if entry.get("o") in ("would_deny", "deny"):
            repeat_bytes += entry.get("s") or 0
    out = f"re-read guard: {mode()}"
    if counts:
        # ponytail: whole-file size / 4, so a ranged read overstates; read the transcript if the exact figure matters.
        out += (
            f"\nlogged {sum(counts.values())} Reads: {counts['allow']} allowed, {counts['would_deny']} would be blocked, "
            f"{counts['deny']} blocked, {counts['retry']} repeated straight after a block; "
            f"repeats were at most ~{repeat_bytes // 4:,} tokens of file"
        )
    return out


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)


def _state_file(session_id: str, agent_id: str = "") -> Path:
    # One folder per session; a subagent starts with an empty context, so it gets its own file in it.
    return agent_home() / "reads" / _safe(session_id) / f"{_safe(agent_id) or 'main'}.jsonl"


def reset(session_id: str) -> None:
    if session_id:
        shutil.rmtree(agent_home() / "reads" / _safe(session_id), ignore_errors=True)
    # ponytail: folders of sessions that never compact stay behind (a few KB each); prune by age if they pile up.


def check(payload: dict) -> str:
    """Reason to deny this Read, or "" to let it run."""
    current = mode()
    if payload.get("tool_name") != "Read" or not payload.get("session_id") or current == "off":
        return ""
    tool_input = payload.get("tool_input") or {}
    raw = tool_input.get("file_path")
    if not raw:
        return ""
    path = os.path.normcase(os.path.abspath(os.path.join(payload.get("cwd") or "", raw)))
    try:
        st = os.stat(path)
    except OSError:
        return ""  # let Read report the error
    key = [path, tool_input.get("offset"), tool_input.get("limit"), tool_input.get("pages")]
    session_id, agent_id = str(payload["session_id"]), str(payload.get("agent_id") or "")
    state = _state_file(session_id, agent_id)
    last = None
    if state.is_file():
        for line in state.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("k") == key:
                last = entry
    unchanged = bool(last and last["m"] == st.st_mtime_ns and last["s"] == st.st_size)
    deny = current == "on" and unchanged and not last.get("denied")
    if current == "on":
        outcome = "deny" if deny else "retry" if unchanged else "allow"
    else:
        outcome = "would_deny" if unchanged else "allow"
    now = datetime.now(timezone.utc)
    # ponytail: recorded before the Read runs, so a Read that then fails still counts as read;
    # move this to a PostToolUse hook if failed reads turn out to matter.
    entry = {"k": key, "m": st.st_mtime_ns, "s": st.st_size,
             "ts": last["ts"] if deny else now.strftime("%H:%M:%S UTC"), "denied": deny}
    state.parent.mkdir(parents=True, exist_ok=True)
    with state.open("a", encoding="utf-8") as f:  # one short append per call, so parallel reads don't clobber
        f.write(json.dumps(entry) + "\n")
    # The durable log: survives compaction, holds no paths or file contents.
    with _log_file().open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now.isoformat(timespec="seconds"), "sid": session_id, "sub": bool(agent_id),
                            "mode": current, "o": outcome, "s": st.st_size}) + "\n")
    if not deny:
        return ""
    return (
        f"You already read {raw} (same range) at {last['ts']} in this conversation, and the file has not changed "
        "since. Use that earlier output instead of reading it again. If it is no longer in your context, "
        "repeat the same Read and it will go through."
    )
