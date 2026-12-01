import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


class LedgerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_bytes((TOOLS.parent / "examples/bench.json").read_bytes())
        self.db = self.root / "ledger.sqlite"

    def cli(self, action, *args, expect=0):
        result = subprocess.run([sys.executable, str(TOOLS / "bench.py"), "--db", str(self.db),
                                 action, str(self.manifest), *args], text=True, capture_output=True)
        if expect is None:
            return result
        self.assertEqual(result.returncode, expect, result.stderr)
        return result.stdout.strip()

    def test_identity_and_validation(self):
        before = self.cli("key")
        obj = json.loads(self.manifest.read_text())
        self.manifest.write_text(json.dumps(dict(reversed(list(obj.items()))), indent=4))
        self.assertEqual(self.cli("key"), before)
        obj["trial"]["replicate"] += 1
        self.manifest.write_text(json.dumps(obj))
        self.assertNotEqual(self.cli("key"), before)
        obj["trial"]["replicate"] = True
        self.manifest.write_text(json.dumps(obj))
        self.cli("key", expect=2)
        self.manifest.write_text('{"schema":1,"schema":2}')
        self.cli("key", expect=2)
        self.assertFalse(self.db.exists())

    def test_race_and_reuse(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            attempts = list(pool.map(lambda n: self.cli("reserve", "--owner", f"worker-{n}", expect=None), range(6)))
        self.assertEqual(sorted(r.returncode for r in attempts), [0, 11, 11, 11, 11, 11])
        claim = json.loads(next(r.stdout for r in attempts if r.returncode == 0))
        self.assertFalse(any("token" in json.loads(r.stdout) for r in attempts if r.returncode == 11))
        receipt = self.root / "result.json"
        data = {"key": claim["key"], "checks": {"fixture_complete": True}, "measurements": {"steps": 4}}
        receipt.write_text(json.dumps(data))
        finish = ("--token", claim["token"], "--evidence", str(receipt))
        self.cli("finish", "--token", "another-token", "--evidence", str(receipt), expect=2)
        self.cli("finish", *finish)
        self.cli("finish", *finish)
        receipt.unlink()
        reuse = json.loads(self.cli("reserve", "--owner", "other", expect=10))
        self.assertEqual(reuse["evidence"], data)
        data["measurements"]["steps"] = 5
        receipt.write_text(json.dumps(data))
        self.cli("finish", *finish, expect=2)
        self.assertEqual(json.loads(self.cli("status"))["evidence"]["measurements"]["steps"], 4)

    def test_bad_evidence_and_orphan_recovery(self):
        claim = json.loads(self.cli("reserve", "--owner", "stopped-worker"))
        receipt = self.root / "bad.json"
        for key, passed in [(claim["key"], False), ("wrong-key", True)]:
            receipt.write_text(json.dumps({"key": key, "checks": {"completed": passed},
                                           "measurements": {"steps": 2}}))
            self.cli("finish", "--token", claim["token"], "--evidence", str(receipt), expect=2)
        self.assertEqual(json.loads(self.cli("status"))["state"], "running")
        self.cli("recover", "--attempt", "2", "--reason", "wrong attempt", expect=2)
        self.cli("recover", "--attempt", "1", "--reason", "operator confirmed worker stopped")
        retry = json.loads(self.cli("reserve", "--owner", "new-worker"))
        self.assertEqual(retry["attempt"], 2)
        self.cli("recover", "--attempt", "1", "--reason", "late recovery", expect=2)
        self.cli("abort", "--token", claim["token"], "--reason", "stale owner", expect=2)
        self.cli("abort", "--token", retry["token"], "--reason", "window closed")
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM runs WHERE state='aborted'").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
