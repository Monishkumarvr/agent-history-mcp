import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_history_mcp import switch
from agent_history_mcp.graph import HistoryGraphIndex
from agent_history_mcp.search import search_smart

from fixtures import all_adapters, write_claude_session, write_codex_session


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        (self.repo / ".git").mkdir(parents=True)
        write_codex_session(self.root, "rollout-2026-05-08-billing", str(self.repo),
                            [("user", "Move billing to the new redis client"),
                             ("bash", "pytest tests/test_billing.py", "ConnectionError: redis timeout", 1),
                             ("assistant", "Tests still time out.")], start="2026-05-08T09:00:00Z")
        write_claude_session(self.root, "claude-gone", str(self.repo / "worktrees" / "gone"),
                             [("user", "Polish the invoice page"), ("assistant", "Done & 100% ready.")],
                             start="2026-05-01T09:00:00Z", title="Invoice page")
        self.index = HistoryGraphIndex(self.root / "graph.sqlite")
        self.index.refresh(adapters=all_adapters(self.root))

    def tearDown(self):
        self.index.close()
        self.tmp.cleanup()

    def _run(self, answers, query="redis billing", **kwargs):
        out = io.StringIO()
        with mock.patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(out), \
                mock.patch.object(switch, "agent_command", lambda name: [name + "-program"]), \
                mock.patch.object(switch.signal, "signal"), \
                mock.patch.object(switch.subprocess, "call", return_value=0) as call:
            code = switch.run(self.index, lambda q: search_smart(self.index, q, ["claude", "codex"], 5), query, **kwargs)
        return code, call, out.getvalue()

    def test_opens_the_picked_session_in_its_folder(self):
        code, call, _ = self._run(["1", "3"])
        self.assertEqual(code, 0)
        command = call.call_args.args[0]
        self.assertEqual(command[:2], ["opencode-program", "--prompt"])
        self.assertIn("ConnectionError: redis timeout", command[2])
        self.assertIn("rollout-2026-05-08-billing", command[2])
        self.assertEqual(call.call_args.kwargs["cwd"], str(self.repo.resolve()))  # real spelling, not "c:/..."

    def test_new_words_search_again_and_a_deleted_worktree_opens_its_repository(self):
        code, call, _ = self._run(["9", "invoice page", "1"], agent="claude")
        self.assertEqual(code, 0)
        self.assertIn("Polish the invoice page", call.call_args.args[0][-1])
        self.assertTrue(os.path.samefile(call.call_args.kwargs["cwd"], self.repo))

    def test_empty_answer_or_print_opens_nothing(self):
        for answers, kwargs, expected in (([""], {}, 1), (["1", ""], {}, 1), (["1"], {"print_only": True}, 0)):
            code, call, out = self._run(answers, **kwargs)
            self.assertEqual(code, expected)
            call.assert_not_called()
        self.assertIn("Move billing to the new redis client", out)

    @unittest.skipUnless(os.name == "nt", "drive letters")
    def test_session_at_the_top_of_a_drive(self):
        drive = Path(self.root.anchor)
        self.assertEqual(Path(switch.session_folder({"project": drive.drive.lower()}, ".")[0]).resolve(), drive.resolve())

    def test_npm_cmd_files_are_bypassed(self):
        script = self.root / "node_modules" / "@openai" / "codex" / "bin" / "codex.js"
        script.parent.mkdir(parents=True)
        script.touch()
        found = {"codex": str(self.root / "codex.CMD"), "node": "node.exe", "opencode": str(self.root / "opencode.cmd")}
        with mock.patch.object(switch.shutil, "which", found.get):
            self.assertEqual(switch.agent_command("codex"), ["node.exe", str(script)])
            self.assertIsNone(switch.agent_command("opencode"))  # target missing: never fall back to cmd.exe
            self.assertIsNone(switch.agent_command("antigravity"))


if __name__ == "__main__":
    unittest.main()
