import subprocess
import tempfile
import unittest
from pathlib import Path


HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "commit-msg"
MESSAGE = "fix(cache): coalesce expert loads\n\nWait for the shared DMA fence.\n\nSpec: CAC-01\nTest: simulator passed\n"


class CommitFormat(unittest.TestCase):
    def accepts(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "message")
            path.write_text(text)
            return subprocess.run([HOOK, path], capture_output=True).returncode == 0

    def test_message(self):
        self.assertTrue(self.accepts(MESSAGE))
        for remove in ("(cache)", "Wait for the shared DMA fence.", "Spec: CAC-01", "Test: simulator passed"):
            with self.subTest(remove=remove):
                self.assertFalse(self.accepts(MESSAGE.replace(remove, "")))

    def test_breaking(self):
        msg = MESSAGE.replace("):", ")!:")
        self.assertFalse(self.accepts(msg))
        self.assertTrue(self.accepts(msg + "BREAKING CHANGE: use a new snapshot.\n"))
