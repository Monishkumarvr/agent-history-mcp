"""
Keep what context compaction drops.

Compaction swaps a long conversation for a short summary; on real history it kept
a median 12% of tokens (Claude) and 23% (Codex). The transcript on disk still has
everything, so nothing has to be lost:

  - the PreCompact hook writes a checkpoint built from the transcript (no model call),
  - the SessionStart hook (source "compact") puts that checkpoint back into context,
  - session_recall searches the transcript for the exact text the summary dropped.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .handoff import _clip, digest_session
from .model import Event, agent_home
from .redact import redact
from .sources.claude import parse_claude_session_file
from .sources.codex import parse_codex_session_file

RECALL_SOURCES = ("claude", "codex")
_WINDOW = 300          # chars of context on each side of a recall match
_MESSAGE_CHARS = 20000
_SAFE_ID_RE = re.compile(r"^[\w.-]+$")


def find_transcript(session_id: str, source: str, root: Path) -> Path | None:
    """Transcript file for a session id (a unique prefix works for Claude)."""
    session_id = (session_id or "").strip()
    if not _SAFE_ID_RE.match(session_id):  # the id goes into a glob pattern
        return None
    if source == "claude":
        matches = list(root.glob(f"projects/*/{session_id}*.jsonl"))
    elif source == "codex":
        matches = [p for d in ("sessions", "archived_sessions") for p in (root / d).rglob(f"*{session_id}*.jsonl")]
    else:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


def load_session(path: Path, source: str, full_output: bool = False) -> dict | None:
    # Subagent transcripts are skipped: compaction only drops the main conversation.
    if source == "claude":
        return parse_claude_session_file(path, include_subagents=False, full_output=full_output)
    return parse_codex_session_file(path, full_output=full_output)


def build_checkpoint(session: dict, session_id: str, source: str, trigger: str = "") -> str:
    events = session["events"]
    row = {
        "source": source, "session_id": session_id, "title": session["session_title"],
        "started_at": session["started_at"], "ended_at": session["ended_at"],
        "git_branch": session["git_branch"],
    }
    digest = digest_session(row, events)
    # Only what native summaries lose. On 514 real compactions they already covered 85% of the user
    # messages and 92% of the "where it stopped" notes, but missed about 80% of the failed commands.
    # The hook cannot compare with the summary itself: SessionStart runs before the summary is available.
    lines = [f"# Kept from before context compaction{f' ({trigger})' if trigger else ''}"]
    if digest.open_todos:
        lines.append("**Open todos:**")
        lines.extend(f"- [ ] {_clip(t, 120)}" for t in digest.open_todos[:5])
    dead = [(cmd, n) for cmd, n, recovered in digest.dead_ends if not recovered][:3]
    if dead:
        lines.append("**Failed repeatedly (don't retry blindly):**")
        lines.extend(f"- `{_clip(cmd, 100)}` failed {n}×" for cmd, n in dead)
    repeated = {cmd for cmd, _ in dead}
    failed = [(cmd, err) for cmd, err in digest.unresolved if " ".join(cmd.split()) not in repeated][:3]
    if failed:
        lines.append("**Last failed, no later success seen:**")
        lines.extend(f"- `{_clip(cmd, 100)}` → {_clip(err, 100)}" for cmd, err in failed)
    lines.append(
        "For exact wording, code, errors or decisions the summary dropped, call "
        f'session_recall(session_id="{session_id}", source="{source}", query="...").'
    )
    return redact("\n".join(lines))


def checkpoint_path(source: str, session_id: str) -> Path:
    safe = re.sub(r"[^\w.-]", "_", session_id)
    return agent_home() / "compactions" / f"{source}-{safe}.md"


def write_checkpoint(transcript: Path, session_id: str, source: str, trigger: str = "") -> Path | None:
    session = load_session(transcript, source)
    if not session:
        return None
    path = checkpoint_path(source, session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_checkpoint(session, session_id, source, trigger), encoding="utf-8")
    return path


def read_checkpoint(source: str, session_id: str) -> str:
    path = checkpoint_path(source, session_id)
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _event_text(e: Event) -> str:
    return " ".join(filter(None, (e.command, " ".join(e.paths), e.text)))


def _best_window(lowered: str, terms: list[str]) -> tuple[int, int]:
    """(how many different terms, where) for the stretch of text that holds the most of them."""
    found = sorted((m.start(), t) for t in terms for m in re.finditer(re.escape(t), lowered))
    best, at, left = 0, 0, 0
    inside: Counter = Counter()
    for pos, term in found:
        inside[term] += 1
        while pos - found[left][0] > _WINDOW:
            old = found[left][1]
            inside[old] -= 1
            if not inside[old]:
                del inside[old]
            left += 1
        if len(inside) > best:
            best, at = len(inside), found[left][0]
    return best, at


def _snippet(text: str, at: int) -> str:
    start, end = max(0, at - _WINDOW // 2), at + _WINDOW * 3 // 2
    return ("…" if start else "") + " ".join(text[start:end].split()) + ("…" if end < len(text) else "")


def _page(head: str, text: str, offset: int) -> str:
    text = redact(text)  # before cutting, so a cut can't hide a secret from the patterns
    offset = max(0, offset)
    end = offset + _MESSAGE_CHARS
    more = f"\n…[{len(text) - end} more chars; continue with offset={end}]" if len(text) > end else ""
    return f"{head}\n{text[offset:end]}{more}"


def recall(
    session: dict, query: str = "", message: int | None = None, max_hits: int = 5,
    event: int | None = None, offset: int = 0,
) -> str:
    """Search one session's full transcript, or return one message or tool event in full."""
    messages = session["messages"]
    if message is not None:
        if not 0 <= message < len(messages):
            return f"message must be between 0 and {len(messages) - 1}."
        m = messages[message]
        return _page(f"[m{message}] {m['role']} {m['ts']}", m["text"], offset)
    if event is not None:
        e = next((e for e in session["events"] if e.idx == event), None)
        if e is None:
            return f"No event e{event} in session {session['session_id']}."
        return _page(f"[e{event}] {e.kind} {e.tool} {e.ts[:16]}", _event_text(e), offset)

    terms = list(dict.fromkeys(t for t in re.findall(r"\w[\w.-]*", (query or "").lower()) if len(t) > 1))
    if not terms:
        return "Pass a query, or message=N / event=N to read one item in full."
    # Skip session_recall itself: its calls repeat the query, so they always looked like the best match.
    candidates = [(f"m{i}", f"{m['role']} {m['ts']}", m["text"]) for i, m in enumerate(messages)]
    candidates += [
        (f"e{e.idx}", f"{e.kind} {e.tool} {e.ts[:16]}", _event_text(e))
        for e in session["events"] if e.kind in ("tool_call", "tool_result") and not e.tool.endswith("session_recall")
    ]
    scored = []
    for order, (ref, label, text) in enumerate(candidates):
        lowered = text.lower()
        score = sum(1 for t in terms if t in lowered)
        if score:
            near, _at = _best_window(lowered, terms)
            scored.append((near, score, order, ref, label, text))
    if not scored:
        return f"No match for {query!r} in session {session['session_id']}."
    # Words close together first: a long output can contain every word somewhere without being about them.
    # ponytail: substring term counting, no ranking model; add BM25 if recall quality is poor.
    scored.sort(key=lambda s: (-s[0], -s[1], -s[2]))
    lines = [f"{len(scored)} match(es) for {query!r}; showing {min(max_hits, len(scored))}. Read one in full: [mN] with message=N, [eN] with event=N."]
    for _near, score, _order, ref, label, text in scored[:max(1, max_hits)]:
        text = redact(text)
        _n, at = _best_window(text.lower(), terms)
        where = f", at char {at} of {len(text)}" if len(text) > _MESSAGE_CHARS else ""
        lines.append(f"\n[{ref}] {label} ({score}/{len(terms)} terms{where})\n{_snippet(text, at)}")
    return "\n".join(lines)
