"""search_history: which sessions it finds, and that it answers while changed files are added by another process."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_history_mcp import server
from agent_history_mcp.graph import HistoryGraphIndex, RefreshStats
from agent_history_mcp.search import search_smart
from agent_history_mcp.sources.codex import CodexAdapter
from test_graph import _append_jsonl, _codex_msg


def _run(path, call_id, output, tool="exec_command"):
    """One command and its output, as Codex writes them."""
    ts = "2026-05-07T10:00:00Z"
    _append_jsonl(path, {"type": "response_item", "timestamp": ts, "payload": {
        "type": "function_call", "name": tool, "call_id": call_id, "arguments": json.dumps({"cmd": "make deploy"})}})
    _append_jsonl(path, {"type": "response_item", "timestamp": ts, "payload": {
        "type": "function_call_output", "call_id": call_id, "output": output}})


class SearchFreshnessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.codex = root / ".codex"
        self.db = root / "graph.sqlite"
        sessions = self.codex / "sessions" / "2026" / "05" / "07"
        sessions.mkdir(parents=True)
        self.first = sessions / "rollout-first.jsonl"
        self.second = sessions / "rollout-second.jsonl"
        for path, word in ((self.first, "walrus"), (self.second, "pelican")):
            _append_jsonl(path, _codex_msg("user", f"why does the {word} importer fail"))
            _append_jsonl(path, _codex_msg("assistant", f"the {word} importer needs a retry"))
        self.adapters = [CodexAdapter(self.codex)]
        self.index = HistoryGraphIndex(self.db)
        self.addCleanup(lambda: self.index.close())
        self.index.refresh(adapters=self.adapters)

    def ids(self, query):
        return sorted(h.session_id for h in search_smart(self.index, query, ["codex"], 5))

    def pending(self):
        return self.index._count_pending(*self.index._discover(self.adapters, RefreshStats()))

    def fts(self, query):
        return self.index.conn.execute("SELECT COUNT(*) FROM msg_fts WHERE msg_fts MATCH ?", (query,)).fetchone()[0]

    def ranked(self, query, project=None, max_results=5):
        """Session names in result order, from the word search alone."""
        with mock.patch("agent_history_mcp.search.search_fuzzy", side_effect=AssertionError("fell back to fuzzy")):
            hits = search_smart(self.index, query, ["codex"], max_results, project)
        return [h.session_id.removeprefix("rollout-") for h in hits]

    def test_words_may_contain_punctuation_and_sit_in_different_messages(self):
        _append_jsonl(self.first, _codex_msg("user", "change the docker-compose port"))
        _append_jsonl(self.first, _codex_msg("assistant", "moved the auth timeout to config.toml"))
        self.index.refresh(adapters=self.adapters)
        for query in ("docker-compose port", "fix auth/login timeout", "config.toml model", 'port: "timeout"', "port AND ("):
            self.assertEqual(self.ranked(query)[:1], ["first"], query)
        self.assertEqual(sorted(self.ranked("the")), ["first", "second"])  # only stop words: still searched
        for query in ("", "?!", "__"):
            self.assertEqual(self.ids(query), [], query)

    def test_hindi_and_separate_accents_stay_whole_words(self):
        _append_jsonl(self.first, _codex_msg("user", "हिन्दी e\u0301le\u0301phant"))
        _append_jsonl(self.second, _codex_msg("user", "ह x न x द le le phant"))
        self.index.refresh(adapters=self.adapters)
        for query in ("हिन्दी", "e\u0301le\u0301phant", "éléphant"):
            self.assertEqual(self.ranked(query), ["first"], query)

    def test_a_rare_word_once_in_a_long_session_beats_a_common_word_everywhere(self):
        _append_jsonl(self.first, _codex_msg("user", "ostrich importer"))
        for n in range(30):
            _append_jsonl(self.first, _codex_msg("assistant", f"unrelated step {n}"))
        self.index.refresh(adapters=self.adapters)
        self.assertEqual(self.ranked("importer ostrich"), ["first", "second"])

    def test_project_filter_applies_before_the_result_limit(self):
        for path, cwd in ((self.first, "/work/one"), (self.second, "/work/two")):
            _append_jsonl(path, {"type": "session_meta", "timestamp": "2026-05-07T10:00:00Z", "payload": {"cwd": cwd}})
        self.index.refresh(adapters=self.adapters)
        self.assertEqual(self.ranked("walrus importer", max_results=1), ["first"])
        self.assertEqual(self.ranked("walrus importer", project="/work/two", max_results=1), ["second"])

    def test_a_misspelled_only_word_still_finds_the_session(self):
        self.assertEqual(self.ids("walruss"), self.ids("walrus"))

    def test_text_index_follows_changed_files_and_keeps_deleted_ones(self):
        self.assertEqual((self.fts("walrus"), self.fts("pelican")), (2, 2))
        _append_jsonl(self.first, _codex_msg("user", "and the ostrich exporter"))
        self.assertEqual(self.pending(), 1)
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("walrus"), self.fts("ostrich")), (2, 1))
        self.second.unlink()
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("pelican"), self.pending()), (2, 0))
        self.index.conn.execute("DELETE FROM msg_fts")
        self.index.reread_all()
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("pelican"), self.fts("walrus"), self.pending()), (2, 2, 0))

    def test_a_failed_read_keeps_the_indexed_copy(self):
        _append_jsonl(self.first, _codex_msg("user", "and the ostrich exporter"))
        real_open = Path.open

        def locked(path, *args, **kwargs):
            if path == self.first:
                raise PermissionError("locked")
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", locked):
            stats = self.index.refresh(adapters=self.adapters)
        self.assertIn("will retry", " ".join(stats.diagnostics))
        self.assertEqual(self.fts("walrus"), 2)
        self.index.refresh(adapters=self.adapters)  # readable again: picked up without another edit
        self.assertEqual((self.fts("walrus"), self.fts("ostrich")), (2, 1))

        _append_jsonl(self.first, _codex_msg("user", "and the heron exporter"))
        with mock.patch.object(self.adapters[0], "parse", side_effect=ValueError("bad")):
            self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("walrus"), self.pending()), (2, 0))

    def test_catches_up_when_an_older_version_wrote_the_index(self):
        self.index.conn.executescript("DELETE FROM msg_fts; DELETE FROM fts_state;")
        self.assertFalse(self.index.searchable())
        self.index.refresh(adapters=self.adapters)
        self.assertEqual(self.fts("walrus"), 2)

    def test_finds_words_deep_in_tool_output_and_shows_them(self):
        _run(self.first, "c1", "filler line\n" * 300 + "narwhal exited early\n" + "filler line\n" * 300)
        _run(self.second, "c2", "narwhal", tool="mcp__agent-history__search_history")
        self.index.refresh(adapters=self.adapters)
        self.assertEqual(self.ranked("narwhal"), ["first"])  # the other only quotes a search result
        hit = search_smart(self.index, "narwhal", ["codex"], 5)[0]
        self.assertIn("narwhal exited early", hit.output_text)
        self.assertLess(len(hit.output_text), 1500)
        self.assertIn("walrus importer needs a retry", hit.answer_text)
        self.assertEqual(self.fts("deploy"), 0)  # commands are not searched
        _append_jsonl(self.first, _codex_msg("user", "one more line"))
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("narwhal"), self.fts("walrus")), (1, 2))
        self.first.unlink()
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("narwhal"), self.pending()), (1, 0))

    def test_tool_output_is_masked_in_the_index(self):
        key = "-----BEGIN PRIVATE KEY-----\n" + "narwhalkey\n" * 100 + "-----END PRIVATE KEY-----"
        _run(self.first, "c1", "password=hunter2pelt\n" + "x\n" * 3800 + key)  # the key crosses the length limit
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("hunter2pelt"), self.fts("narwhalkey"), self.fts("password")), (0, 0, 1))

    def test_adds_tool_output_to_sessions_an_older_version_indexed(self):
        _run(self.first, "c1", "narwhal")
        self.index.refresh(adapters=self.adapters)
        self.index.conn.executescript("DELETE FROM msg_fts WHERE role = 'tool'; DELETE FROM output_files;")
        self.assertEqual(self.pending(), 2)
        self.index.refresh(adapters=self.adapters)
        self.assertEqual((self.fts("narwhal"), self.fts("walrus"), self.pending()), (1, 2, 0))

    def test_reads_work_and_no_wait_gives_up_while_another_process_writes(self):
        writer = sqlite3.connect(self.db)
        self.addCleanup(writer.close)
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("DELETE FROM messages")
        _append_jsonl(self.first, _codex_msg("user", "one more line"))
        started = time.perf_counter()
        self.assertEqual(len(self.ids("walrus")), 1)
        stats = self.index.refresh(adapters=self.adapters, wait=False)
        self.assertLess(time.perf_counter() - started, 5)
        self.assertEqual((stats.sessions_indexed, stats.diagnostics), (0, ["another process is refreshing the index"]))
        writer.rollback()
        self.assertEqual(self.index.refresh(adapters=self.adapters).sessions_indexed, 1)

    def test_session_start_hook_does_not_wait_for_another_process(self):
        writer = sqlite3.connect(self.db)
        self.addCleanup(writer.close)
        writer.execute("BEGIN IMMEDIATE")
        _append_jsonl(self.first, _codex_msg("user", "one more line"))
        env = {**os.environ, "AGENT_HISTORY_GRAPH_DB": str(self.db), "CODEX_PATH": str(self.codex),
               "AGENT_HISTORY_HOME": str(self.codex.parent / "home"), "AGENT_HISTORY_SOURCES": "codex",
               "PYTHONPATH": str(Path(server.__file__).resolve().parents[1])}
        subprocess.run([sys.executable, "-m", "agent_history_mcp", "hook", "session-start"], env=env, check=True,
                       input=json.dumps({"source": "startup", "cwd": str(self.codex)}), text=True, timeout=30)

    def test_search_answers_at_once_and_the_new_text_arrives_from_the_background(self):
        env = {"AGENT_HISTORY_GRAPH_DB": str(self.db), "CODEX_PATH": str(self.codex), "AGENT_HISTORY_SOURCES": "codex",
               "PYTHONPATH": str(Path(server.__file__).resolve().parents[1])}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(HistoryGraphIndex, "search", side_effect=AssertionError("used the graph")), \
                mock.patch.object(HistoryGraphIndex, "_discover", side_effect=AssertionError("checked every file")), \
                mock.patch.multiple(server, _graph_index=self.index, _adapters=self.adapters, _refresher=None):
            _append_jsonl(self.first, _codex_msg("user", "and the ostrich exporter"))
            out = server.search_history("walrus")
            self.assertIn("walrus importer needs a retry", out)
            self.assertIn("Index last updated", out)
            self.assertEqual(server._refresher.wait(60), 0)
            self.assertIn("ostrich exporter", server.search_history("ostrich"))
            self.assertEqual(server._refresher.wait(60), 0)


if __name__ == "__main__":
    unittest.main()
