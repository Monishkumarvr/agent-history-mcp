"""
Persistent local index of coding-agent history: sessions, messages, events and a
word index (FTS5) in one SQLite file, refreshed incrementally.

The module, class and file keep the name "graph" from the knowledge graph earlier
versions built here, because existing installs point at them.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from pathlib import Path

from .model import Event, agent_home, project_root
from .sources import SOURCE_NAMES, SourceAdapter
from .sources.claude import ClaudeAdapter
from .sources.codex import CodexAdapter


DEFAULT_DB_PATH = agent_home() / "history_graph.sqlite"
# Raising this drops every table, and sessions whose transcript is gone cannot be read again: migrate those first.
SCHEMA_VERSION = 4
# Put before files.source once a transcript is gone. No adapter has such a name, so a refresh leaves the
# session alone, and so does an older version of this package, which would delete it otherwise.
GONE = "gone:"
# Built by earlier versions and read by nothing now; compact() removes them.
OLD_GRAPH_TABLES = ("edges", "message_terms", "session_terms", "nodes")

WRITE_WAIT_SECONDS = 120     # how long to wait for another process that is refreshing the index
FTS_SLOT = 1 << 20           # message rowids in msg_fts are fts_state.id * FTS_SLOT + msg_idx
_FTS_OUTPUT = FTS_SLOT // 2  # tool outputs use the upper half of the slot: ... + _FTS_OUTPUT + event idx


@dataclass
class RefreshStats:
    files_seen: int = 0
    files_added: int = 0
    files_changed: int = 0
    files_removed: int = 0
    files_unchanged: int = 0
    sessions_indexed: int = 0
    per_source: dict[str, int] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, int]:
        return {
            "files_seen": self.files_seen,
            "files_added": self.files_added,
            "files_changed": self.files_changed,
            "files_removed": self.files_removed,
            "files_unchanged": self.files_unchanged,
            "sessions_indexed": self.sessions_indexed,
        }


def session_filters(
    sources: list[str] | None,
    project: str | None,
    days_back: int | None,
    alias: str = "s",
) -> tuple[list[str], list]:
    """SQL WHERE clauses shared by every query that scopes sessions."""
    clauses: list[str] = []
    params: list = []
    if sources is not None:
        valid = [s for s in sources if s in SOURCE_NAMES]
        clauses.append(f"{alias}.source IN ({','.join('?' for _ in valid) or 'NULL'})")
        params.extend(valid)
    if project:
        root = project_root(project)
        clauses.append(f"({alias}.project = ? OR {alias}.cwd = ? OR {alias}.cwd LIKE ?)")
        params.extend([root, root, root.rstrip("/") + "/%"])
    if days_back is not None and days_back > 0:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
        clauses.append(f"({alias}.ended_at >= ? OR ({alias}.ended_at = '' AND {alias}.session_date >= ?))")
        params.extend([cutoff, cutoff[:10]])
    return clauses, params


def event_from_row(row: sqlite3.Row) -> Event:
    return Event(
        idx=row["idx"],
        ts=row["ts"] or "",
        kind=row["kind"],
        text=row["text"] or "",
        tool=row["tool"] or "",
        canon_tool=row["canon_tool"] or "",
        command=row["command"] or "",
        cmd_sig=row["cmd_sig"] or "",
        paths=json.loads(row["paths"]) if row["paths"] else [],
        is_error=bool(row["is_error"]),
        exit_code=row["exit_code"],
        call_id=row["call_id"] or "",
        meta=json.loads(row["meta"]) if row["meta"] else {},
    )


def _session_key(source: str, session_id: str) -> str:
    return f"session:{source}:{session_id}"


def _message_key(source: str, session_id: str, idx: int) -> str:
    return f"message:{source}:{session_id}:{idx:06d}"


class HistoryGraphIndex:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path or os.environ.get("AGENT_HISTORY_GRAPH_DB") or DEFAULT_DB_PATH).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=WRITE_WAIT_SECONDS)
        self.conn.row_factory = sqlite3.Row
        self._use_wal()
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _use_wal(self) -> None:
        """WAL lets searches read the last finished index while another process refreshes it."""
        if self.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            return
        self.conn.execute("PRAGMA busy_timeout = 0")
        try:
            self.conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.OperationalError:
            pass  # another process has the file open; the next start tries again
        self.conn.execute(f"PRAGMA busy_timeout = {WRITE_WAIT_SECONDS * 1000}")

    def _init_schema(self) -> None:
        self.conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None or row["value"] != str(SCHEMA_VERSION):
            # The database is derived from history files, so an old schema is simply rebuilt.
            # installed_skills is our own record of writes and survives the rebuild.
            tables = [
                r["name"]
                for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
                if r["name"] not in ("meta", "installed_skills") and not r["name"].startswith("sqlite_")
            ]
            for table in tables:
                self.conn.execute(f"DROP TABLE IF EXISTS {table}")
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
            )
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                session_key TEXT,
                change_token TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_key TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                session_date TEXT NOT NULL,
                path TEXT NOT NULL,
                cwd TEXT NOT NULL DEFAULT '',
                project TEXT NOT NULL DEFAULT '',
                git_branch TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                started_at TEXT NOT NULL DEFAULT '',
                ended_at TEXT NOT NULL DEFAULT '',
                n_messages INTEGER NOT NULL DEFAULT 0,
                n_user INTEGER NOT NULL DEFAULT 0,
                n_tool_calls INTEGER NOT NULL DEFAULT 0,
                n_errors INTEGER NOT NULL DEFAULT 0,
                tools_available INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS events (
                session_key TEXT NOT NULL,
                idx INTEGER NOT NULL,
                ts TEXT,
                kind TEXT NOT NULL,
                text TEXT,
                tool TEXT,
                canon_tool TEXT,
                command TEXT,
                cmd_sig TEXT,
                paths TEXT,
                is_error INTEGER NOT NULL DEFAULT 0,
                exit_code INTEGER,
                call_id TEXT,
                meta TEXT,
                PRIMARY KEY(session_key, idx)
            );

            CREATE TABLE IF NOT EXISTS api_calls (
                session_key TEXT NOT NULL,
                idx INTEGER NOT NULL,
                ts TEXT,
                model TEXT,
                sidechain INTEGER NOT NULL DEFAULT 0,
                input INTEGER NOT NULL DEFAULT 0,
                cache_read INTEGER NOT NULL DEFAULT 0,
                cache_write_5m INTEGER NOT NULL DEFAULT 0,
                cache_write_1h INTEGER NOT NULL DEFAULT 0,
                output INTEGER NOT NULL DEFAULT 0,
                reasoning INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(session_key, idx)
            );

            CREATE TABLE IF NOT EXISTS installed_skills (
                name TEXT NOT NULL,
                path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                candidate_id TEXT,
                steps TEXT,
                installed_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                message_key TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                msg_idx INTEGER NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                ts TEXT,
                FOREIGN KEY(session_key) REFERENCES sessions(session_key) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions(source);
            CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project, ended_at);
            CREATE INDEX IF NOT EXISTS idx_events_tool ON events(canon_tool, cmd_sig);
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_key, msg_idx);

            CREATE TABLE IF NOT EXISTS fts_state (
                id INTEGER PRIMARY KEY,
                session_key TEXT NOT NULL UNIQUE,
                token TEXT NOT NULL
            );

            -- Files whose tool output is in msg_fts. Older versions do not write it, so a file they
            -- indexed has no matching row here and is read again.
            CREATE TABLE IF NOT EXISTS output_files (
                path TEXT PRIMARY KEY,
                change_token TEXT NOT NULL
            );
            """
        )
        try:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS msg_fts USING fts5("
                "text, session_id UNINDEXED, source UNINDEXED, role UNINDEXED, msg_idx UNINDEXED)"
            )
        except sqlite3.OperationalError:
            pass  # Python built without FTS5: keyword search falls back to fuzzy matching
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # Read helpers shared by search, handoff, analytics, and skills

    def session_rows(
        self,
        sources: list[str] | None = None,
        project: str | None = None,
        days_back: int | None = None,
        limit: int | None = None,
        order: str = "ended_at DESC",
    ) -> list[sqlite3.Row]:
        clauses, params = session_filters(sources, project, days_back)
        sql = f"SELECT * FROM sessions s WHERE {' AND '.join(clauses) or '1=1'} ORDER BY {order}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.conn.execute(sql, params).fetchall()

    def events_for(self, session_key: str, kinds: tuple[str, ...] | None = None) -> list[Event]:
        sql = "SELECT * FROM events WHERE session_key = ?"
        params: list = [session_key]
        if kinds:
            sql += f" AND kind IN ({','.join('?' for _ in kinds)})"
            params.extend(kinds)
        sql += " ORDER BY idx"
        events = [event_from_row(row) for row in self.conn.execute(sql, params).fetchall()]
        # The table keeps 500 characters and errors usually come last, so failed ones get the longer copy in the word index.
        state = self.conn.execute("SELECT id FROM fts_state WHERE session_key = ?", (session_key,)).fetchone()
        for event in events:
            if state and event.is_error and event.kind == "tool_result":
                try:
                    row = self.conn.execute("SELECT text FROM msg_fts WHERE rowid = ?",
                                            (state[0] * FTS_SLOT + _FTS_OUTPUT + event.idx,)).fetchone()
                except sqlite3.OperationalError:
                    break  # no FTS5 in this Python build
                event.search_text = row[0] if row else ""
        return events

    def calls_for(self, session_key: str) -> list[sqlite3.Row]:
        """Per-API-call token usage, in time order."""
        return self.conn.execute("SELECT * FROM api_calls WHERE session_key = ? ORDER BY idx", (session_key,)).fetchall()

    def searchable(self) -> bool:
        """True once a refresh has filled the text index, so a search can answer without refreshing first."""
        return self.conn.execute("SELECT 1 FROM fts_state LIMIT 1").fetchone() is not None

    def last_indexed_at(self) -> float:
        return self.conn.execute("SELECT MAX(updated_at) FROM files").fetchone()[0] or 0.0

    def load_session(self, session_key: str) -> dict | None:
        """One session with its messages."""
        row = self.conn.execute("SELECT * FROM sessions WHERE session_key = ?", (session_key,)).fetchone()
        if row is None:
            return None
        head = {
            "session_id": row["session_id"], "session_title": row["title"],
            "session_date": row["session_date"], "source": row["source"],
        }
        messages = [
            {"role": m["role"], "text": m["text"], "ts": m["ts"] or "", **head}
            for m in self.conn.execute(
                "SELECT role, text, ts FROM messages WHERE session_key = ? ORDER BY msg_idx", (session_key,)
            )
        ]
        return {**head, "session_key": session_key, "project": row["project"], "messages": messages}

    def load_sessions(self, sources: list[str] | None = None, project: str | None = None) -> list[dict]:
        """Rebuild session/message dicts from the index for fuzzy search (no JSONL re-parse)."""
        rows = self.session_rows(sources, project, order="session_date DESC, ended_at DESC")
        sessions: dict[str, dict] = {}
        for row in rows:
            sessions[row["session_key"]] = {
                "session_id": row["session_id"],
                "session_title": row["title"],
                "session_date": row["session_date"],
                "source": row["source"],
                "session_key": row["session_key"],
                "project": row["project"],
                "messages": [],
            }
        if not sessions:
            return []
        for msg in self.conn.execute("SELECT session_key, role, text, ts FROM messages ORDER BY session_key, msg_idx"):
            session = sessions.get(msg["session_key"])
            if session is None:
                continue
            session["messages"].append({
                "role": msg["role"],
                "text": msg["text"],
                "ts": msg["ts"] or "",
                "session_id": session["session_id"],
                "session_title": session["session_title"],
                "session_date": session["session_date"],
                "source": session["source"],
            })
        return [s for s in sessions.values() if s["messages"]]

    def find_session(self, session_id: str, source: str | None = None) -> sqlite3.Row | None:
        sql = "SELECT * FROM sessions WHERE (session_id = ? OR session_id LIKE ?)"
        params: list = [session_id, f"{session_id}%"]
        if source:
            sql += " AND source = ?"
            params.append(source)
        return self.conn.execute(sql + " ORDER BY session_id = ? DESC LIMIT 1", (*params, session_id)).fetchone()

    def refresh(
        self,
        codex_path: Path | None = None,
        claude_path: Path | None = None,
        adapters: list[SourceAdapter] | None = None,
        wait: bool = True,
    ) -> RefreshStats:
        """
        Incrementally sync the index with every adapter's units. Passing
        codex_path/claude_path keeps the original two-source API.
        wait=False gives up at once when another process is already refreshing.
        """
        stats = RefreshStats()
        if adapters is None:
            adapters = []
            if codex_path:
                adapters.append(CodexAdapter(codex_path))
            if claude_path:
                adapters.append(ClaudeAdapter(claude_path))

        discovered, scanned_sources = self._discover(adapters, stats)
        if not self._count_pending(discovered, scanned_sources):
            stats.files_unchanged = len(discovered)
            return stats

        # One writer at a time. Take the lock before deciding what to do: whoever held it may have
        # just indexed the same files, and parsing them again is the expensive part.
        try:
            if not wait:
                self.conn.execute("PRAGMA busy_timeout = 0")
            self.conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if wait or "locked" not in str(exc):
                raise
            stats.diagnostics.append("another process is refreshing the index")
            return stats
        finally:
            self.conn.execute(f"PRAGMA busy_timeout = {WRITE_WAIT_SECONDS * 1000}")
        try:
            self._apply_changes(discovered, self._known_files(), scanned_sources, stats)
            self._sync_fts()
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise
        return stats

    def _known_files(self) -> dict[str, sqlite3.Row]:
        rows = self.conn.execute(
            "SELECT f.path, f.source, f.session_key, "
            "CASE WHEN o.change_token = f.change_token THEN f.change_token END AS change_token "
            "FROM files f LEFT JOIN output_files o ON o.path = f.path"
        ).fetchall()
        return {row["path"]: row for row in rows}

    def _count_pending(self, discovered: dict[str, tuple[SourceAdapter, object]], scanned_sources: set[str]) -> int:
        known = self._known_files()
        changed = sum(
            path not in known or known[path]["change_token"] != unit.change_token
            for path, (_adapter, unit) in discovered.items()
        )
        removed = sum(path not in discovered and row["source"] in scanned_sources for path, row in known.items())
        return changed + removed or sum(map(len, self._stale_fts()))

    @staticmethod
    def _discover(
        adapters: list[SourceAdapter], stats: RefreshStats
    ) -> tuple[dict[str, tuple[SourceAdapter, object]], set[str]]:
        discovered: dict[str, tuple[SourceAdapter, object]] = {}
        scanned_sources: set[str] = set()
        for adapter in adapters:
            adapter.diagnostics = []
            try:
                units = adapter.discover() if adapter.available() else []
            except Exception as exc:  # an unreadable store must not break the other sources
                stats.diagnostics.append(f"{adapter.name}: discovery failed ({type(exc).__name__}: {exc})")
                continue
            scanned_sources.add(adapter.name)
            stats.diagnostics.extend(f"{adapter.name}: {msg}" for msg in adapter.diagnostics)
            for unit in units:
                discovered[unit.key] = (adapter, unit)
        stats.files_seen = len(discovered)
        return discovered, scanned_sources

    def _apply_changes(
        self,
        discovered: dict[str, tuple[SourceAdapter, object]],
        known_paths: dict[str, sqlite3.Row],
        scanned_sources: set[str],
        stats: RefreshStats,
    ) -> None:
        for path, row in known_paths.items():
            # Agents clean up old transcripts, so the index may hold the only copy left: keep the session.
            # Only sources that were scanned count; a missing source is not a deletion.
            if path not in discovered and row["source"] in scanned_sources:
                self.conn.execute("UPDATE files SET source = ? WHERE path = ?", (GONE + row["source"], path))
                stats.files_removed += 1

        for path_key, (adapter, unit) in discovered.items():
            known = known_paths.get(path_key)
            if known and known["change_token"] == unit.change_token:
                stats.files_unchanged += 1
                continue

            # Read first, replace after: a failed read keeps the copy that is already indexed.
            old_key = known["session_key"] if known else None
            session, failed = None, False
            try:
                session = adapter.parse(unit)
            except OSError as exc:  # locked or briefly unreadable: leave the token alone so the next refresh retries
                stats.diagnostics.append(f"{adapter.name}: could not read {path_key} ({type(exc).__name__}), will retry")
                continue
            except Exception as exc:
                stats.diagnostics.append(f"{adapter.name}: could not parse {path_key} ({type(exc).__name__})")
                failed = True
            session_key = old_key if failed else None
            if old_key and not failed:
                self._delete_session(old_key)
            if session:
                self._drop_moved(_session_key(session["source"], session["session_id"]), path_key)
                session_key = self._index_session(session, path_key)
                stats.sessions_indexed += 1
                stats.per_source[adapter.name] = stats.per_source.get(adapter.name, 0) + 1

            self.conn.execute(
                """
                INSERT OR REPLACE INTO files(path, source, session_key, change_token, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (path_key, adapter.name, session_key, unit.change_token, time.time()),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO output_files(path, change_token) VALUES (?, ?)", (path_key, unit.change_token)
            )
            if known:
                stats.files_changed += 1
            else:
                stats.files_added += 1

    def _drop_moved(self, session_key: str, new_path: str) -> None:
        """A session read from a new place replaces the copy kept from the place it is gone from."""
        gone = self.conn.execute(
            "SELECT path FROM files WHERE session_key = ? AND path != ? AND source LIKE ?",
            (session_key, new_path, GONE + "%"),
        ).fetchall()
        if gone:
            self._delete_session(session_key)
        for row in gone:
            self.conn.execute("DELETE FROM files WHERE path = ?", (row["path"],))
            self.conn.execute("DELETE FROM output_files WHERE path = ?", (row["path"],))

    def reread_all(self) -> None:
        """Make the next refresh read every transcript that still exists again."""
        self.conn.execute("DELETE FROM output_files")  # a file without a row here counts as changed
        self.conn.execute("UPDATE fts_state SET token = ''")  # and every message is put in the word index again
        self.conn.commit()

    def compact(self) -> None:
        """Remove what earlier versions' graph left behind and give unused space back to the disk."""
        self.conn.execute("BEGIN IMMEDIATE")
        for table in OLD_GRAPH_TABLES:
            self.conn.execute(f"DROP TABLE IF EXISTS {table}")
        self.conn.commit()
        self.conn.execute("VACUUM")
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # The text index follows files.change_token, so it also catches up on sessions written by
    # an older version of this package that does not know about msg_fts.
    _FTS_WANTED = """
        SELECT session_key, MIN(change_token) || '|' || MAX(change_token) AS token
        FROM files WHERE session_key IS NOT NULL GROUP BY session_key
    """

    def _stale_fts(self) -> tuple:
        """(sessions whose text must be indexed again, ids of sessions that are gone), or () when current."""
        try:
            self.conn.execute("SELECT rowid FROM msg_fts LIMIT 1")
        except sqlite3.OperationalError:
            return ()  # no FTS5 in this Python build
        changed = [
            (r["session_key"], r["token"]) for r in self.conn.execute(
                f"SELECT w.session_key, w.token FROM ({self._FTS_WANTED}) w "
                "LEFT JOIN fts_state s ON s.session_key = w.session_key WHERE s.token IS NOT w.token"
            )
        ]
        gone = [
            r["id"] for r in self.conn.execute(
                "SELECT id FROM fts_state WHERE session_key NOT IN "
                "(SELECT session_key FROM files WHERE session_key IS NOT NULL)"
            )
        ]
        return (changed, gone) if changed or gone else ()

    def _sync_fts(self) -> None:
        changed, gone = self._stale_fts() or ((), ())
        for state_id in gone:
            self._clear_fts(state_id, 0, FTS_SLOT)
            self.conn.execute("DELETE FROM fts_state WHERE id = ?", (state_id,))
        for session_key, token in changed:
            self.conn.execute(
                "INSERT INTO fts_state(session_key, token) VALUES (?, ?) "
                "ON CONFLICT(session_key) DO UPDATE SET token = excluded.token", (session_key, token),
            )
            state_id = self.conn.execute("SELECT id FROM fts_state WHERE session_key = ?", (session_key,)).fetchone()[0]
            self._clear_fts(state_id, 0, _FTS_OUTPUT)
            self.conn.execute(
                "INSERT INTO msg_fts(rowid, text, session_id, source, role, msg_idx) "
                "SELECT ? + m.msg_idx, m.text, s.session_id, s.source, m.role, m.msg_idx "
                "FROM messages m JOIN sessions s ON s.session_key = m.session_key WHERE m.session_key = ?",
                (state_id * FTS_SLOT, session_key),
            )

    def _clear_fts(self, state_id: int, start: int, stop: int) -> None:
        first = state_id * FTS_SLOT
        self.conn.execute("DELETE FROM msg_fts WHERE rowid BETWEEN ? AND ?", (first + start, first + stop - 1))

    def _index_outputs(self, session: dict, session_key: str) -> None:
        """Tool outputs go straight into the word index: the events table only keeps their first 500 characters."""
        # An empty token makes _sync_fts add the messages of a session it has not seen.
        self.conn.execute("INSERT OR IGNORE INTO fts_state(session_key, token) VALUES (?, '')", (session_key,))
        state_id = self.conn.execute("SELECT id FROM fts_state WHERE session_key = ?", (session_key,)).fetchone()[0]
        rows, msg_idx = [], -1
        for event in session.get("events") or []:
            if event.kind in ("user", "assistant"):
                msg_idx += 1  # one such event per message, so this is the message the output came after
            elif event.search_text:
                rows.append((state_id * FTS_SLOT + _FTS_OUTPUT + event.idx, event.search_text,
                             session["session_id"], session["source"], "tool", max(msg_idx, 0)))
        try:
            self._clear_fts(state_id, _FTS_OUTPUT, FTS_SLOT)
            self.conn.executemany(
                "INSERT INTO msg_fts(rowid, text, session_id, source, role, msg_idx) VALUES (?, ?, ?, ?, ?, ?)", rows
            )
        except sqlite3.OperationalError as exc:
            if "msg_fts" not in str(exc) and "fts5" not in str(exc):
                raise
            # no FTS5 in this Python build

    def _delete_session(self, session_key: str) -> None:
        for table in ("events", "api_calls", "messages", "sessions"):
            self.conn.execute(f"DELETE FROM {table} WHERE session_key = ?", (session_key,))

    def _index_session(self, session: dict, path: str) -> str:
        source = session["source"]
        session_id = session["session_id"]
        session_key = _session_key(source, session_id)
        events = session.get("events") or []
        self.conn.execute(
            """
            INSERT OR REPLACE INTO sessions(
                session_key, session_id, source, title, session_date, path,
                cwd, project, git_branch, model, input_tokens, output_tokens,
                started_at, ended_at, n_messages, n_user, n_tool_calls, n_errors, tools_available
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_key, session_id, source, session["session_title"], session["session_date"], path,
                session.get("cwd", ""), session.get("project", ""), session.get("git_branch", ""),
                session.get("model", ""), session.get("input_tokens", 0), session.get("output_tokens", 0),
                session.get("started_at", ""), session.get("ended_at", ""), len(session["messages"]),
                sum(1 for m in session["messages"] if m["role"] == "user"),
                sum(1 for e in events if e.kind == "tool_call"),
                sum(1 for e in events if e.kind == "tool_result" and e.is_error),
                1 if session.get("tools_available", True) else 0,
            ),
        )
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO events(
                session_key, idx, ts, kind, text, tool, canon_tool, command, cmd_sig,
                paths, is_error, exit_code, call_id, meta
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(session_key, *event.as_row()) for event in events],
        )
        self._index_outputs(session, session_key)
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO api_calls(
                session_key, idx, ts, model, sidechain, input, cache_read,
                cache_write_5m, cache_write_1h, output, reasoning
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (session_key, i, c["ts"], c["model"], int(c["sidechain"]), c["input"], c["cache_read"],
                 c["cache_write_5m"], c["cache_write_1h"], c["output"], c["reasoning"])
                for i, c in enumerate(session.get("calls") or [])
            ],
        )

        self.conn.executemany(
            """
            INSERT OR REPLACE INTO messages(message_key, session_key, msg_idx, role, text, ts)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (_message_key(source, session_id, idx), session_key, idx, msg["role"], msg["text"], msg.get("ts", ""))
                for idx, msg in enumerate(session["messages"])
            ],
        )
        return session_key
