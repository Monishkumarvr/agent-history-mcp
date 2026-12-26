"""
Search across unified session message lists.

  1. FTS5 (stdlib sqlite3): any of the query's words may match, and BM25 (SQLite's relevance
     score: rare words count more, long messages count less) ranks the messages and the tool
     outputs. A session is as good as its single best one.
  2. Answer-aware context: returns Q/A pairs (problem + solution) instead of +/-N neighbours
  3. rapidfuzz fallback: when no word matches anywhere, or Python was built without FTS5
"""

from __future__ import annotations
import sqlite3
import unicodedata
from dataclasses import dataclass

from .graph import FTS_SLOT


# Data model

@dataclass
class SearchHit:
    session_id:    str
    session_title: str
    session_date:  str
    source:        str           # claude | codex | gemini | opencode | cursor
    matched_role:  str           # "user" | "assistant" | "tool"; what triggered the match
    question_text: str | None    # user-side message text (may be None at session boundary)
    question_ts:   str | None
    answer_text:   str | None    # assistant-side message text (may be None at session boundary)
    answer_ts:     str | None
    output_text:   str | None = None  # the matching part of a tool output


# Private helper: answer-aware Q&A pair

def _build_qa_pair(
    session: dict,
    match_idx: int,
) -> tuple[dict | None, dict | None]:
    """
    Given a session and the index of the matched message, return (question, answer)
    where question is the user turn and answer is the assistant turn.

    Scans up to MAX_SCAN adjacent messages to find the right pairing.
    Returns None for either side if no suitable message is found.
    """
    MAX_SCAN = 3
    msgs = session["messages"]
    matched = msgs[match_idx]

    if matched["role"] == "user":
        question = matched
        answer = None
        for j in range(match_idx + 1, min(len(msgs), match_idx + MAX_SCAN + 1)):
            if msgs[j]["role"] == "assistant":
                answer = msgs[j]
                break
    else:  # "assistant"
        answer = matched
        question = None
        for j in range(match_idx - 1, max(-1, match_idx - MAX_SCAN - 1), -1):
            if msgs[j]["role"] == "user":
                question = msgs[j]
                break

    return question, answer


# FTS5 search

_STOP_WORDS = frozenset(
    "the a an and or of to in on for with by from is are was were be it its "
    "this that not when then only into per vs at as".split()
)


def _fts_query(query: str) -> str:
    """
    'fix auth/login timeout' -> '"fix" OR "auth" OR "login" OR "timeout"'.

    Quoting each word keeps punctuation from being read as FTS5 syntax. OR is there because the
    words of a query are usually spread over several messages of the right session.
    """
    # Marks (category M) are Hindi vowel signs and separate accents: part of the word, though not "alnum".
    spaced = "".join(c if c.isalnum() or c == "_" or unicodedata.category(c)[0] == "M" else " " for c in query.lower())
    words = list(dict.fromkeys(spaced.split()))
    useful = [w for w in words if len(w) > 1 and w not in _STOP_WORDS]
    return " OR ".join(f'"{w}"' for w in useful or words)


def search_fts(
    index,
    query: str,
    sources: list[str],
    max_results: int,
    project: str | None = None,
) -> list[SearchHit]:
    """
    Sessions ordered by their best BM25-ranked message, each with its Q&A pair.
    Raises sqlite3.OperationalError if this Python has no FTS5 (caller handles it).
    """
    match = _fts_query(query)
    if not match:
        return []
    # Only the row number and score: the other columns are stored after the text, so reading them
    # here would load the whole text of every matching row.
    rows = index.conn.execute("SELECT rank, rowid FROM msg_fts WHERE msg_fts MATCH ?", (match,)).fetchall()

    # Newest session first, so equal ranks resolve the same way on every machine.
    sessions = index.session_rows(sources, project, order="session_date DESC, ended_at DESC")
    position = {s["session_key"]: i for i, s in enumerate(sessions)}
    position = {state_id: position.get(key) for state_id, key in index.conn.execute("SELECT id, session_key FROM fts_state")}

    best: dict[int, tuple] = {}  # position -> (rank, position, rowid); lower rank is better
    for rank, rowid in rows:
        at = position.get(rowid // FTS_SLOT)
        if at is not None:
            found = (rank, at, rowid)
            best[at] = min(found, best.get(at, found))

    hits: list[SearchHit] = []
    for _rank, at, rowid in sorted(best.values())[:max_results]:
        session = index.load_session(sessions[at]["session_key"])
        row = index.conn.execute(
            "SELECT role, msg_idx, CASE role WHEN 'tool' THEN snippet(msg_fts, 0, '', '', '...', 64) END "
            "FROM msg_fts WHERE msg_fts MATCH ? AND rowid = ?", (match, rowid)
        ).fetchone()
        if session is None or row is None or (row[0] != "tool" and row[1] >= len(session["messages"])):
            continue  # another process re-indexed this session between the reads
        role, msg_idx, output = row
        q, a = _build_qa_pair(session, msg_idx) if msg_idx < len(session["messages"]) else (None, None)
        hits.append(SearchHit(
            session_id    = session["session_id"],
            session_title = session["session_title"],
            session_date  = session["session_date"],
            source        = session["source"],
            matched_role  = role,
            question_text = q["text"][:1500] if q else None,
            question_ts   = q["ts"]          if q else None,
            answer_text   = a["text"][:1500] if a else None,
            answer_ts     = a["ts"]          if a else None,
            output_text   = output[:1500] if output else None,
        ))

    return hits


# rapidfuzz fallback

def search_fuzzy(
    sessions: list[dict],
    query: str,
    max_results: int,
) -> list[SearchHit]:
    """
    partial_ratio fuzzy search as fallback when FTS5 finds nothing or fails.
    Returns [] silently if rapidfuzz is not installed.
    """
    try:
        from rapidfuzz import process
        from rapidfuzz.fuzz import partial_ratio
    except ImportError:
        return []

    THRESHOLD = 65
    places = [(session, idx) for session in sessions for idx in range(len(session["messages"]))]
    texts = [session["messages"][idx]["text"] for session, idx in places]
    # Best score first; equal scores keep message order.
    matches = process.extract(query, texts, scorer=partial_ratio, processor=None, score_cutoff=THRESHOLD, limit=None)
    scored = [(score, *places[at]) for _text, score, at in matches]

    # One hit per session (highest-scoring message wins)
    seen: set[str] = set()
    hits: list[SearchHit] = []
    for _score, session, idx in scored:
        sid = session["session_id"]
        if sid in seen:
            continue
        seen.add(sid)
        q, a = _build_qa_pair(session, idx)
        hits.append(SearchHit(
            session_id    = sid,
            session_title = session["session_title"],
            session_date  = session["session_date"],
            source        = session["source"],
            matched_role  = session["messages"][idx]["role"],
            question_text = q["text"][:1500] if q else None,
            question_ts   = q["ts"]          if q else None,
            answer_text   = a["text"][:1500] if a else None,
            answer_ts     = a["ts"]          if a else None,
        ))
        if len(hits) >= max_results:
            break

    return hits


# Orchestrator

def search_smart(
    index,
    query: str,
    sources: list[str],
    max_results: int = 5,
    project: str | None = None,
) -> list[SearchHit]:
    """
    Word search, then the slower fuzzy search if no word was found.
    """
    try:
        hits = search_fts(index, query, sources, max_results, project)
        if hits:
            return hits
    except sqlite3.OperationalError:
        pass  # Python built without FTS5 -> fall through to fuzzy

    sessions = index.load_sessions(sources, project)
    sessions.sort(key=lambda s: sources.index(s["source"]))  # equal scores: source order, then newest
    return search_fuzzy(sessions, query, max_results)


# Formatters

def format_hits(hits: list[SearchHit], query: str) -> str:
    """Format search hits as readable text for Claude's context."""
    if not hits:
        return f'No results found for "{query}".'

    lines = [f'Found {len(hits)} session(s) matching "{query}":\n']

    for i, hit in enumerate(hits, 1):
        lines.append(
            f"-- Result {i} ------------------------------------------\n"
            f"Source : {hit.source.upper()}\n"
            f"Session: {hit.session_title}\n"
            f"Date   : {hit.session_date}\n"
            f"ID     : {hit.session_id[:36]}\n"
        )

        if hit.question_text is not None:
            ts = f" {hit.question_ts}" if hit.question_ts else ""
            lines.append(f"[YOU ASKED]{ts}")
            lines.append(hit.question_text)
            lines.append("")

        if hit.answer_text is not None:
            ts = f" {hit.answer_ts}" if hit.answer_ts else ""
            lines.append(f"[ANSWER]{ts}")
            lines.append(hit.answer_text)
        elif hit.question_text is not None:
            lines.append("[ANSWER] (no response recorded)")

        if hit.output_text is not None:
            lines.append("")
            lines.append("[MATCHING TOOL OUTPUT]")
            lines.append(hit.output_text)

        lines.append("")

    return "\n".join(lines)


def format_session(session: dict, max_messages: int = 30, events: list | None = None) -> str:
    """Format a full session as readable text, optionally with tool events."""
    if events is not None:
        return _format_session_events(session, events, max_messages)
    msgs = session["messages"][:max_messages]
    truncated = len(session["messages"]) > max_messages

    lines = [
        f"Source : {session['source'].upper()}",
        f"Session: {session['session_title']}",
        f"Date   : {session['session_date']}",
        f"ID     : {session['session_id'][:36]}",
        f"Messages: {len(session['messages'])}"
        + (f" (showing first {max_messages})" if truncated else ""),
        "-" * 60,
    ]

    for msg in msgs:
        role_label = "YOU  " if msg["role"] == "user" else "AGENT"
        lines.append(f"\n[{role_label}] {msg['ts']}")
        lines.append(msg["text"][:2000])

    return "\n".join(lines)


def _format_session_events(session: dict, events: list, max_messages: int) -> str:
    """Interleave messages with tool calls/results (message text is a preview)."""
    lines = [
        f"Source : {session['source'].upper()}",
        f"Session: {session.get('session_title') or session.get('title', '')}",
        f"Date   : {session['session_date']}",
        f"ID     : {session['session_id'][:36]}",
    ]
    if session.get("project"):
        lines.append(f"Project: {session['project']}" + (f" (branch {session['git_branch']})" if session.get("git_branch") else ""))
    lines.append("-" * 60)

    shown_messages = 0
    shown_tools = 0
    truncated = False
    for event in events:
        if event.kind in ("user", "assistant"):
            if shown_messages >= max_messages:
                truncated = True
                break
            shown_messages += 1
            label = "YOU  " if event.kind == "user" else "AGENT"
            lines.append(f"\n[{label}] {event.ts[:16].replace('T', ' ')}")
            lines.append(event.text)
        elif event.kind == "tool_call":
            if shown_tools >= max_messages * 4:
                truncated = True
                break
            shown_tools += 1
            side = " (subagent)" if event.meta.get("sidechain") else ""
            lines.append(f"  > {event.canon_tool or event.tool}{side}: {event.text[:200]}")
        elif event.kind == "tool_result" and (event.is_error or event.canon_tool == "shell"):
            status = "ERROR" if event.is_error else "ok"
            code = f" exit {event.exit_code}" if event.exit_code not in (None, 0) else ""
            first = event.text.strip().splitlines()[0][:160] if event.text.strip() else ""
            lines.append(f"    < {status}{code} {first}")
        elif event.kind == "system" and event.meta.get("signal"):
            lines.append(f"  ! {event.meta['signal']}")
    if truncated:
        lines.append("\n... truncated (raise max_messages to see more)")
    lines.append("\n(Message text is a preview here; call without include_tools for full messages.)")
    return "\n".join(lines)
