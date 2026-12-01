"""Exercise the foreground lease with real processes on a local filesystem."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPT = Path(__file__).with_name("host_lease.py")


class HostLeaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cli = [sys.executable, str(SCRIPT), "--directory", str(self.root / "locks")]

    def call(self, *args):
        return subprocess.run(self.cli + list(args), capture_output=True, text=True, timeout=3)

    def state(self):
        return json.loads(self.call("status").stdout)["state"]

    def waiter(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate():
            self.assertLess(time.monotonic(), deadline, "timed out waiting for process")
            time.sleep(0.02)

    def test_exit_and_release(self):
        self.assertEqual(self.state(), "free")
        result = self.call("run", "--owner", "a", "--purpose", "bench", "--",
                           sys.executable, "-c", "raise SystemExit(42)")
        self.assertEqual(result.returncode, 42, result.stderr)
        self.assertEqual(self.state(), "free")

    def test_supervisor_loss_and_foreground_child_crash(self):
        ready = self.root / "ready"
        child_code = ("import os, pathlib, sys, time; "
                      "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)")
        supervisor = subprocess.Popen(self.cli + ["run", "--owner", "job-a",
                                      "--purpose", "gpu", "--", sys.executable, "-c",
                                      child_code, str(ready)], start_new_session=True)
        try:
            self.waiter(lambda: ready.exists() and ready.read_text().isdigit())
            child_pid = int(ready.read_text())
            supervisor.kill()
            supervisor.wait(timeout=3)
            marker = self.root / "incorrectly-ran"
            rival = self.call("run", "--owner", "job-b", "--purpose", "maintenance", "--",
                              sys.executable, "-c", "import pathlib,sys;pathlib.Path(sys.argv[1]).touch()",
                              str(marker))
            self.assertEqual(rival.returncode, 75, rival.stderr)
            self.assertEqual(json.loads(rival.stderr)["last_holder_record"]["owner"], "job-a")
            self.assertFalse(marker.exists())
            self.assertEqual(self.state(), "busy")
            os.kill(child_pid, signal.SIGKILL)
            self.waiter(lambda: self.state() == "free")
        finally:
            try:
                os.killpg(supervisor.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            supervisor.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
