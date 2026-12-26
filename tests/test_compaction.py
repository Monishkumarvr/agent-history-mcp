import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_history_mcp import compaction

from fixtures import _append, write_claude_session, write_codex_session

LONG_ASK = "Keep the public API stable. " + "Background detail. " * 60 + "Never touch migrations/0007_billing.py."


class CompactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.project = str(self.root / "repo")
        Path(self.project).mkdir()
        self.transcript = write_claude_session(self.root, "sess-abc123", self.project, [
            ("user", LONG_ASK),
            ("bash", "pytest -q", "FAILED tests/test_api.py::test_refund - KeyError: 'currency'", 1),
            ("edit", f"{self.project}/api/refund.py"),
            ("todo", [("Fix refund currency", "completed"), ("Update changelog", "pending")]),
            ("assistant", "Refund now defaults the currency; changelog is next."),
        ])
        _append(self.transcript, {"type": "system", "subtype": "compact_boundary", "timestamp": "2026-05-07T10:30:00.000Z"})
        self.env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "AGENT_HISTORY_HOME": str(self.root / "home"),
            "CLAUDE_PATH": str(self.root / ".claude"),
            "CODEX_PATH": str(self.root / ".codex"),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _hook(self, name: str, payload: dict, *extra: str) -> str:
        return subprocess.run(
            [sys.executable, "-m", "agent_history_mcp.cli", "hook", name, *extra],
            input=json.dumps(payload), capture_output=True, text=True, env=self.env, timeout=60, check=True,
        ).stdout

    def test_pre_compact_checkpoint_is_reinjected_after_compaction(self):
        out = self._hook("pre-compact", {"session_id": "sess-abc123", "transcript_path": str(self.transcript),
                                         "cwd": self.project, "trigger": "auto"})
        self.assertEqual(out.strip(), "")
        context = json.loads(self._hook("session-start", {"session_id": "sess-abc123", "source": "compact"}))
        text = context["hookSpecificOutput"]["additionalContext"]
        self.assertIn("Update changelog", text)
        self.assertIn("KeyError: 'currency'", text)
        self.assertNotIn("Fix refund currency", text)  # finished todo
        self.assertNotIn("Keep the public API stable", text)  # the native summary keeps user messages
        self.assertIn('session_recall(session_id="sess-abc123"', text)

    def test_hooks_stay_silent_without_a_checkpoint(self):
        self.assertEqual(self._hook("pre-compact", {"session_id": "x"}).strip(), "")
        self.assertEqual(self._hook("session-start", {"session_id": "missing", "source": "compact"}).strip(), "")

    def test_recall_finds_dropped_text_and_returns_messages_in_full(self):
        path = compaction.find_transcript("sess-abc", "claude", self.root / ".claude")
        self.assertEqual(path, self.transcript)
        session = compaction.load_session(path, "claude")
        hits = compaction.recall(session, "0007_billing migrations")
        self.assertIn("[m0]", hits)
        self.assertIn("0007_billing.py", hits)
        self.assertIn("KeyError", compaction.recall(session, "currency KeyError"))
        full = compaction.recall(session, message=0)
        self.assertIn(LONG_ASK, full)
        self.assertIn("between 0 and", compaction.recall(session, message=99))
        self.assertIsNone(compaction.find_transcript("../*", "claude", self.root / ".claude"))

    def test_recall_skips_its_own_calls(self):
        call = {"type": "tool_use", "id": "r1", "name": "mcp__agent-history__session_recall",
                "input": {"session_id": "sess-abc123", "query": "KeyError currency refund"}}
        _append(self.transcript, {"type": "assistant", "timestamp": "2026-05-07T10:31:00.000Z",
                                  "message": {"role": "assistant", "content": [call]}})
        _append(self.transcript, {"type": "user", "timestamp": "2026-05-07T10:31:01.000Z", "message": {
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1",
                                         "content": "2 match(es) for KeyError currency refund"}]}})
        hits = compaction.recall(compaction.load_session(self.transcript, "claude", full_output=True),
                                 "KeyError currency refund")
        self.assertNotIn("session_recall", hits)
        self.assertIn("test_refund - KeyError: 'currency'", hits)

    def test_recall_reaches_the_end_of_a_long_output(self):
        secret = "ghp_" + "a1B2" * 9
        log = "disk line\n" * 3000 + f"token {secret}\nOSError: quota exceeded on volume seven\n" + "tail\n" * 50
        for source, write in (("claude", write_claude_session), ("codex", write_codex_session)):
            path = write(self.root, "sess-long", self.project, [
                ("user", "run it"), ("bash", "make build", log, 1),
                ("bash", "cat notes", "quota " + "x" * 5000 + " volume", 0)])
            session = compaction.load_session(path, source, full_output=True)
            hits = compaction.recall(session, "quota volume seven", max_hits=1)
            self.assertIn("quota exceeded on volume seven", hits, source)
            self.assertNotIn(secret, hits)
            ref = int(hits.split("[e")[-1].split("]")[0])
            first = compaction.recall(session, event=ref)
            self.assertIn("continue with offset=20000", first)
            rest = compaction.recall(session, event=ref, offset=20000)
            self.assertIn("quota exceeded on volume seven", rest)
            self.assertNotIn(secret, rest)
            clipped = compaction.load_session(path, source)  # the hook and the index keep the short form
            self.assertLessEqual(max(len(e.text) for e in clipped["events"]), 500)
        self.assertIn("No event", compaction.recall(session, event=999))

    def test_codex_session_checkpoint(self):
        uuid = "019a0000-aaaa-bbbb-cccc-000000000001"
        write_codex_session(self.root, f"rollout-2026-05-08T09-00-00-{uuid}", self.project,
                            [("user", "Port the exporter to parquet"), ("bash", "make test", "ok", 0)])
        path = compaction.find_transcript(uuid, "codex", self.root / ".codex")
        self.assertIsNotNone(path)
        with mock.patch.dict(os.environ, {"AGENT_HISTORY_HOME": self.env["AGENT_HISTORY_HOME"]}):
            compaction.write_checkpoint(path, uuid, "codex", "auto")
            self.assertIn(f'session_recall(session_id="{uuid}", source="codex"', compaction.read_checkpoint("codex", uuid))

    def test_checkpoint_stays_small_and_lists_a_repeated_failure_once(self):
        steps = [("user", LONG_ASK), ("todo", [("todo " * 80, "pending")] * 20)]
        steps += [("bash", f"tool{i} " + "x" * 500, "boom " * 200, 1) for i in range(20)]
        steps += [("bash", "make deploy", "denied", 1)] * 3
        path = write_claude_session(self.root, "sess-big", self.project, steps)
        text = compaction.build_checkpoint(compaction.load_session(path, "claude"), "sess-big", "claude", "auto")
        self.assertLess(len(text), 2000)
        self.assertEqual(text.count("make deploy"), 1)

    def test_a_secret_cut_in_half_by_clipping_is_still_hidden(self):
        steps = [("user", "deploy"), ("todo", [("a" * 100 + " ghp_" + "Ab3d" * 9, "pending")])]
        path = write_claude_session(self.root, "sess-key", self.project, steps)
        self.assertNotIn("ghp_", compaction.build_checkpoint(compaction.load_session(path, "claude"), "sess-key", "claude"))


if __name__ == "__main__":
    unittest.main()
