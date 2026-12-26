import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_history_mcp import reread


class RereadGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"AGENT_HISTORY_HOME": str(root / "home")})
        self.env.start()
        self.file = root / "a.py"
        self.file.write_text("x = 1\n", encoding="utf-8")

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def read(self, session="s1", agent="", **extra):
        payload = {"session_id": session, "tool_name": "Read", "cwd": self.tmp.name,
                   "tool_input": {"file_path": "a.py", **extra}}
        if agent:
            payload["agent_id"] = agent
        return reread.check(payload)

    def outcomes(self):
        return [json.loads(line)["o"] for line in reread._log_file().read_text(encoding="utf-8").splitlines()]

    def test_observe_is_default_and_never_blocks(self):
        self.assertEqual([self.read(), self.read(), self.read()], ["", "", ""])
        self.assertEqual(self.outcomes(), ["allow", "would_deny", "would_deny"])
        reread.reset("s1")                                       # compaction keeps the log
        self.assertEqual(self.read(), "")
        self.assertEqual(self.outcomes()[-1], "allow")
        status = reread.status()
        self.assertIn("re-read guard: observe", status)
        self.assertIn("logged 4 Reads: 2 allowed, 2 would be blocked", status)
        self.assertNotIn("a.py", reread._log_file().read_text(encoding="utf-8"))  # no paths in the log

    def test_on_denies_once_then_allows(self):
        reread.set_mode("on")
        self.assertEqual(self.read(), "")
        self.assertIn("already read a.py", self.read())
        self.assertEqual(self.read(), "")  # repeating the Read gets through
        self.assertIn("already read", self.read())
        self.assertEqual(self.outcomes(), ["allow", "deny", "retry", "deny"])

    def test_change_range_subagent_and_reset_allow(self):
        reread.set_mode("on")
        self.assertEqual(self.read(), "")
        self.assertEqual(self.read(offset=10, limit=5), "")    # different range
        self.assertEqual(self.read(agent="sub1"), "")          # subagent has its own context
        self.assertEqual(self.read(session="s10"), "")
        os.utime(self.file, ns=(1, 1))                          # file changed
        self.assertEqual(self.read(), "")
        self.assertEqual(self.read(session="s10"), "")
        reread.reset("s1")                                       # compaction, s1 and its subagent only
        self.assertEqual(self.read(), "")
        self.assertEqual(self.read(agent="sub1"), "")
        self.assertIn("already read", self.read(session="s10"))

    def test_off(self):
        reread.set_mode("on")
        self.assertEqual(self.read(), "")
        self.assertEqual(reread.set_mode("off").splitlines()[0], "re-read guard: off")
        self.assertEqual(self.read(), "")  # would be a repeat, but the guard is off
        self.assertEqual(len(self.outcomes()), 1)  # and nothing is logged
        reread.set_mode("on")
        self.assertIn("already read", self.read())

    def test_ignores_other_tools_and_missing_files(self):
        self.assertEqual(reread.check({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "ls"}}), "")
        self.assertEqual(self.read(), "")
        self.file.unlink()
        self.assertEqual(self.read(), "")


if __name__ == "__main__":
    unittest.main()
