import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_history_mcp.redact import redact


class RedactTests(unittest.TestCase):
    def test_masks_common_secrets(self):
        text = (
            "export OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
            "token ghp_abcdefghijklmnopqrstuvwxyz0123456789\n"
            "aws AKIAABCDEFGHIJKLMNOP\n"
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz.123\n"
            "password=hunter2secret\n"
            "postgres://admin:supersecret@db.local/app\n"
        )
        out = redact(text)
        for secret in ("sk-proj-abc", "ghp_abc", "AKIAABCD", "abcdefghijklmnopqrstuvwxyz.123", "hunter2secret", "supersecret"):
            self.assertNotIn(secret, out)
        self.assertIn("postgres://admin:[REDACTED]@db.local/app", out)

    def test_leaves_normal_text_alone(self):
        text = "Run pytest tests/test_api.py and check src/api.py"
        self.assertEqual(redact(text), text)

    def test_masks_passwords_without_a_plain_label(self):
        cases = {
            "table row": "Orin NX\t142000\t\tai\tzebra@4321\t10.0.0.7\tssh ai@10.0.0.7",
            "table row, other shape": "ai\tZe!bra#77\t10.0.0.7",
            "word@digits in prose": "log in as ai with zebra@4321.",
            "user/password": "log in (ai/zebra@4321), then `ai`/zebra@4321 10.0.0.7",
            "env var ending in _PW": "$env:SITE_PW = 'zebra@4321'; deploy",
            "prefixed label": "DB_PASSWORD=zebra4321",
            "prefixed key": "export MY_API_KEY=zebra4321zebra",
            "mixed case": "PassWord=zebra4321",
            "camel case": '"dbPassword": "zebra4321"',
            "escaped json": '{\\"password\\": \\"zebra4321\\"}',
            "sshpass": "sshpass -p 'zebra4321' ssh ai@10.0.0.7",
            "sshpass, short": "sshpass -p zebra ssh ai@10.0.0.7",
            "plink": "plink -ssh -pw zebra4321 ai@10.0.0.7",
            "sudo": "echo zebra4321 | sudo -S reboot",
            "said in words": "the password is zebra4321, try it",
            "url password with /": "postgres://ai:zeb/ra4321@db.local/x",
            "backslash in password": "password=ze\\bra4321",
            "url password with @": "postgres://ai:zebra@43@db.local/x",
        }
        for name, text in cases.items():
            with self.subTest(name):
                out = redact(text)
                self.assertIn("[REDACTED", out)
                self.assertNotRegex(out, r"(?i)ze!?bra|4321|77|@43")

    def test_leaves_lookalikes_alone(self):
        for text in (
            "ssh ai@100.96.10.20 uptime",
            "npm i react@18.2.0 lodash@4 @types/node@22",
            "mail zebra@example.com about it",
            "the password is wrong, reset it",
            "password prompt appears twice",
            "max_tokens=4096 and total_tokens: 123456",
            "pw rules: raw = something, sw: something, npw=something",
            "T12@345 and T13@346",
            "uses: actions/checkout@4 with icons/logo@1024.png",
            "host-1\t10.0.0.7\tup",
            "mkdir -p some/folder1 && ssh -p 22022 ai@10.0.0.7",
            "echo done1234 | tee log",
            "http://localhost:3000/a and b@c.com",
            '"http://localhost:3000","zebra@example.com"',
        ):
            with self.subTest(text):
                self.assertEqual(redact(text), text)

    def test_masking_twice_changes_nothing(self):
        once = redact("ai\tzebra@4321\t10.0.0.7 DB_PASSWORD=zebra4321 sshpass -p zebra4321 x")
        self.assertEqual(redact(once), once)

    def test_can_be_disabled(self):
        with mock.patch.dict(os.environ, {"AGENT_HISTORY_REDACT": "0"}):
            self.assertIn("ghp_", redact("ghp_abcdefghijklmnopqrstuvwxyz0123456789"))


if __name__ == "__main__":
    unittest.main()
