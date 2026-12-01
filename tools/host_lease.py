"""One advisory lease shared by foreground lab jobs on the NVIDIA guest."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def last_record(directory):
    try:
        return json.loads((directory / "holder.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def try_lock(handle):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def report_busy(directory, stream):
    print(json.dumps({"state": "busy", "last_holder_record": last_record(directory)}),
          file=stream)


def status(directory):
    try:
        handle = (directory / "lease.lock").open("rb")
    except FileNotFoundError:
        print('{"state":"free"}')
        return
    with handle:
        if try_lock(handle):
            print('{"state":"free"}')
        else:
            report_busy(directory, sys.stdout)


def run(args):
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("expected -- COMMAND [ARG ...]")
    directory = args.directory
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "lease.lock").open("a+b") as handle:
        if not try_lock(handle):
            report_busy(directory, sys.stderr)
            return 75
        record = {"owner": args.owner, "purpose": args.purpose,
                  "host": socket.gethostname(), "supervisor_pid": os.getpid(),
                  "started_unix": time.time()}
        with tempfile.NamedTemporaryFile("w", dir=directory, delete=False,
                                         encoding="utf-8") as output:
            json.dump(record, output)
        os.replace(output.name, directory / "holder.json")
        # Keep a copy in each foreground process so a lost launcher alone
        # cannot release another process's work. Closing the last FD unlocks.
        fd = handle.fileno()
        env = dict(os.environ, DAFLASH_LEASE_FD=str(fd))
        result = subprocess.run(command, pass_fds=(fd,), env=env)
        return result.returncode if result.returncode >= 0 else 128 - result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("/run/daflash"),
                        help="override only in isolated tests; lab uses /run/daflash")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    worker = commands.add_parser("run")
    worker.add_argument("--owner", required=True, help="non-secret task or agent ID")
    worker.add_argument("--purpose", required=True, choices=("gpu", "bench", "maintenance"))
    worker.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.action == "status":
            return status(args.directory)
        return run(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"lease: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
