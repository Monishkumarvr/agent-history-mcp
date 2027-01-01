import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_history_mcp.graph import OLD_GRAPH_TABLES, HistoryGraphIndex


def _append_jsonl(path: Path, obj: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def _codex_msg(role: str, text: str, ts: str = "2026-05-07T10:00:00Z") -> dict:
    return {
        "type": "response_item",
        "timestamp": ts,
        "payload": {
            "role": role,
            "content": [{"type": "text", "text": text}],
        },
    }


def _found(index: HistoryGraphIndex, words: str) -> list[str]:
    return [r[0] for r in index.conn.execute("SELECT DISTINCT session_id FROM msg_fts WHERE msg_fts MATCH ?", (words,))]


class IndexRefreshTests(unittest.TestCase):
    def test_compact_removes_the_old_graph_and_keeps_the_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            codex = Path(tmp) / ".codex"
            (codex / "sessions").mkdir(parents=True)
            _append_jsonl(codex / "sessions" / "rollout-a.jsonl", _codex_msg("user", "the walrus importer"))
            index = HistoryGraphIndex(Path(tmp) / "graph.sqlite")
            try:
                index.refresh(codex, None)
                for table in OLD_GRAPH_TABLES:
                    index.conn.execute(f"CREATE TABLE {table} (x)")
                index.conn.executemany("INSERT INTO nodes VALUES (?)", [("x" * 1000,)] * 2000)
                index.conn.commit()
                index.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                before = index.db_path.stat().st_size
                index.compact()
                self.assertLess(index.db_path.stat().st_size, before - 1_500_000)
                tables = {r[0] for r in index.conn.execute("SELECT name FROM sqlite_master")}
                self.assertFalse(tables & set(OLD_GRAPH_TABLES))
                self.assertEqual(_found(index, "walrus"), ["rollout-a"])
                self.assertEqual(index.refresh(codex, None).files_unchanged, 1)
            finally:
                index.close()

    def test_incremental_refresh_search_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            codex = root / ".codex"
            session_dir = codex / "sessions" / "2026" / "05" / "07"
            session_dir.mkdir(parents=True)
            session_file = session_dir / "rollout-test-session.jsonl"
            db_path = root / "graph.sqlite"

            _append_jsonl(session_file, _codex_msg("user", "Fix CUDA illegal address after kernel launch"))
            _append_jsonl(
                session_file,
                _codex_msg(
                    "assistant",
                    "The fix was to add cudaDeviceSynchronize around src/kernel.cu and run pytest tests/test_cuda.py.",
                ),
            )

            index = HistoryGraphIndex(db_path)
            try:
                first = index.refresh(codex, None)
                self.assertEqual(first.files_added, 1)
                self.assertEqual(first.sessions_indexed, 1)

                unchanged = index.refresh(codex, None)
                self.assertEqual(unchanged.files_unchanged, 1)
                self.assertEqual(unchanged.sessions_indexed, 0)

                self.assertEqual(_found(index, "CUDA kernel illegal address"), ["rollout-test-session"])

                time.sleep(0.01)
                _append_jsonl(
                    session_file,
                    _codex_msg("user", "Now handle Redis migration timeout", "2026-05-07T10:05:00Z"),
                )
                _append_jsonl(
                    session_file,
                    _codex_msg("assistant", "Use redis.asyncio and increase the migration timeout.", "2026-05-07T10:06:00Z"),
                )

                changed = index.refresh(codex, None)
                self.assertEqual(changed.files_changed, 1)
                self.assertEqual(changed.sessions_indexed, 1)
                self.assertTrue(_found(index, "redis migration timeout"))

                session_file.unlink()
                removed = index.refresh(codex, None)
                self.assertEqual(removed.files_removed, 1)
                self.assertTrue(_found(index, "CUDA kernel illegal address"))
                self.assertEqual(index.refresh(codex, None).files_removed, 0)  # noticed once, then left alone

                # A rebuild reads everything again but must not lose the kept session.
                other = session_file.with_name("rollout-other.jsonl")
                _append_jsonl(other, _codex_msg("user", "Rotate the nginx certificate"))
                index.refresh(codex, None)
                index.reread_all()
                self.assertEqual(index.refresh(codex, None).files_changed, 1)
                self.assertTrue(_found(index, "CUDA kernel illegal address"))

                # The same session turning up in another folder replaces the kept copy.
                moved = session_file.parent / "moved" / session_file.name
                moved.parent.mkdir()
                _append_jsonl(moved, _codex_msg("user", "Only the walrus line is left"))
                index.refresh(codex, None)
                self.assertEqual(len(index.session_rows()), 2)
                self.assertTrue(_found(index, "walrus"))
                self.assertFalse(_found(index, "cudaDeviceSynchronize"))
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
