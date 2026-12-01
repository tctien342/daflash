"""Sample host and cgroup2 RAM headroom for one verified LXC workload.

On the real Linux host, in its initial PID/cgroup namespaces and PID 1's
mount namespace, with permission to read both processes' namespace links,
stream this source:
  python3 -I -B -S - --boot-id UUID --lxc-init PID:START --lxc-subtree /PATH
      --workload PID:START --workload-cgroup MAJOR:MINOR:INO < cgroup_headroom.py
(The example argv is wrapped; START is /proc/PID/stat field 22, in clock ticks.)

Trust boundary: a trusted host operator supplies fresh identity while the
foreground lease is held. Get the LXC init host PID and payload subtree from
the trusted host LXC control plane for the intended container. The payload
subtree must contain both init and workload; init's own member cgroup need
not be the payload root or an ancestor of the workload. Do not infer the
subtree from a common prefix of unverified paths or from guest '/'.

Through trusted launch records and a live rendezvous, identify the host PID
of the actual lease-holding workload (or its in-place exec precursor), not
holder.json's supervisor or just any process in the guest. Verify the live
lease and its inherited FD against the known lock inode and current attempt.
Use host /proc for both process identities and /proc/sys/kernel/random/boot_id. Read the workload's 0:: path
from host /proc/PID/cgroup; stat that directory beneath the full host cgroup2
mount and supply decimal major(st_dev):minor(st_dev):st_ino. If relating a
guest PID to this process, confirm the live namespace/PID mapping and use
only kernel-backed cgroup2 identities, never guest paths or lxcfs counters.
Keep the verified process alive, and coordinate against lease handoff, cgroup
moves, restarts, mounts, or limit changes through the sample and candidate
exec. The candidate must execute in the sampled cgroup; this tool cannot
attest the lease, launcher behavior, or container ID on its own.

No mount/path overrides, PID discovery, shell, or writes. Only a full host
cgroup2 tree and domain cgroups are supported. Trust the host's kernel and
mount administration; this is not attestation against a hostile host. No cgroup cache credit is added.
A pass is sampled headroom, not reserved capacity, NUMA capacity, or permission
to run. Reads are not atomic; transient changes between checks can go unseen.
Exit 0 for sufficient, 1 for proven insufficient, 2 for unknown or CLI misuse.
"""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import os
import re
import stat
import sys


THRESHOLD = 100 * 1024**3
PROC = "/proc"
CGROUP = "/sys/fs/cgroup"
# Linux include/linux/proc_ns.h: reserved namespace inodes, not local PID tests.
INITIAL_PID_NS = 0xEFFFFFFC
INITIAL_CGROUP_NS = 0xEFFFFFFB
READ_MAX = 4 * 1024**2


class Unknown(ValueError):
    """A required observation or association could not be verified."""


def require(condition, reason):
    if not condition:
        raise Unknown(reason)


def numbers(value, count, label):
    fields = value.split(":")
    require(len(fields) == count and all(re.fullmatch(r"[0-9]{1,20}", f) for f in fields),
            f"invalid {label}")
    return tuple(map(int, fields))


def path_parts(value):
    require(value.startswith("/") and not any(ord(c) < 32 or ord(c) == 127 for c in value),
            "invalid cgroup path")
    parts = tuple(value[1:].split("/")) if value != "/" else ()
    require(all(part not in ("", ".", "..") for part in parts), "noncanonical cgroup path")
    return parts


def unique_field(text, key):
    fields = [line[len(key):].strip() for line in text.split("\n") if line.startswith(key)]
    require(len(fields) == 1, f"missing or duplicate {key}")
    return fields[0]


def host_mounts(text, pid):
    expected = {PROC: "proc", CGROUP: "cgroup2"}
    mounts = {}
    metadata_paths = (f"{PROC}/{pid}", f"{PROC}/self")
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        fields, fs_fields = left.split(), right.split()
        require(sep and len(fields) >= 6 and len(fs_fields) == 3, "invalid mountinfo")
        # These paths contain no characters escaped by mountinfo.
        target = fields[4]
        require(not any(target == p or target.startswith(p + "/") for p in metadata_paths),
                "overmounted caller proc metadata")
        if target not in expected:
            continue
        require(target not in mounts, f"stacked mount at {target}")
        require(fields[3] == "/" and fs_fields[0] == expected[target],
                f"wrong or partial mount at {target}")
        mounts[target] = (numbers(fields[0], 1, "mount ID")[0],
                          numbers(fields[2], 2, "mount device"))
    for path in expected:
        require(path in mounts, f"missing mount at {path}")
    return mounts[PROC], mounts[CGROUP]


def file_id(fd):
    s = os.fstat(fd)
    return os.major(s.st_dev), os.minor(s.st_dev), s.st_ino


@contextmanager
def opened(path, parent=None, *, directory=False, missing_ok=False):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    if directory:
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(path, flags, dir_fd=parent)
    except FileNotFoundError:
        if not missing_ok:
            raise
        yield None
        return
    try:
        yield fd
    finally:
        os.close(fd)


class Host:
    """Descriptor-relative reads from validated kernel filesystems."""

    def __init__(self, stack):
        require(sys.platform == "linux", "requires a live Linux host")
        self.proc = stack.enter_context(opened(PROC, directory=True))
        self.cg = stack.enter_context(opened(CGROUP, directory=True))
        self.pid = str(os.getpid())
        self.mounts = self.verify_mounts()

    def read(self, parent, name, mount=None, *, missing_ok=False):
        with opened(name, parent, missing_ok=missing_ok) as fd:
            if fd is None:
                return None
            require(stat.S_ISREG(os.fstat(fd).st_mode), f"not a kernel file: {name}")
            if mount is None:
                # mountinfo/fdinfo bootstrap: check proc device without recursive fdinfo reads.
                require(file_id(fd)[:2] == file_id(self.proc)[:2], "not proc metadata")
            else:
                self.check_mount(fd, mount)
            data = bytearray()
            while len(data) <= READ_MAX:
                chunk = os.read(fd, min(65536, READ_MAX + 1 - len(data)))
                if not chunk:
                    require(not data or data.endswith(b"\n"), f"incomplete kernel file: {name}")
                    return data.decode("utf-8")
                data.extend(chunk)
            raise Unknown(f"kernel file too large: {name}")

    def check_mount(self, fd, mount):
        info = self.read(self.proc, f"{self.pid}/fdinfo/{fd}")
        mnt_id, dev = mount
        require(numbers(unique_field(info, "mnt_id:"), 1, "descriptor mount ID") == (mnt_id,)
                and file_id(fd)[:2] == dev, "descriptor is outside the verified mount")

    def verify_mounts(self):
        require(os.readlink("self", dir_fd=self.proc) == self.pid, "not the caller's host procfs")
        # Bootstrap from the kernel mount table, then check the table file itself.
        path = f"{self.pid}/mountinfo"
        text = self.read(self.proc, path)
        mounts = host_mounts(text, self.pid)
        for fd, mount in zip((self.proc, self.cg), mounts):
            self.check_mount(fd, mount)
        require(text == self.read(self.proc, path, mounts[0]), "mount table changed during read")
        return mounts

    def recheck_mounts(self):
        require(self.verify_mounts() == self.mounts, "host mounts changed")
        for path, fd, mount in zip((PROC, CGROUP), (self.proc, self.cg), self.mounts):
            with opened(path, directory=True) as current:
                self.check_mount(current, mount)
                require(file_id(current) == file_id(fd), f"mount path changed: {path}")

    def directory(self, stack, parent, name, mount):
        fd = stack.enter_context(opened(name, parent, directory=True))
        self.check_mount(fd, mount)
        return fd

    def chain(self, stack, parts):
        fds = [self.cg]
        for part in parts:
            fds.append(self.directory(stack, fds[-1], part, self.mounts[1]))
        return fds

    def proc_read(self, fd, name):
        return self.read(fd, name, self.mounts[0])

    def namespaces(self, proc_fd, *, mount=False):
        with ExitStack() as stack:
            fd = self.directory(stack, proc_fd, "ns", self.mounts[0])
            result = []
            for kind in ("pid", "cgroup", "mnt") if mount else ("pid", "cgroup"):
                target = os.readlink(kind, dir_fd=fd)
                match = re.fullmatch(re.escape(kind) + r":\[([0-9]{1,20})\]", target)
                require(match, f"invalid {kind} namespace link")
                result.append(int(match[1]))
            return tuple(result)

    def verify_host(self, stack):
        me = self.directory(stack, self.proc, self.pid, self.mounts[0])
        init = self.directory(stack, self.proc, "1", self.mounts[0])
        own = self.namespaces(me, mount=True)
        require(own[:2] == (INITIAL_PID_NS, INITIAL_CGROUP_NS)
                and own == self.namespaces(init, mount=True), "not in the initial host namespaces")
        require("memory" in self.read(self.cg, "cgroup.controllers", self.mounts[1]).split(),
                "memory controller is not on the host cgroup2 hierarchy")

    def process(self, fd, expected, *, init=False):
        pid, start = expected
        # The comm field can contain whitespace, newlines, and closing parentheses.
        prefix, end, tail = self.proc_read(fd, "stat").rpartition(")")
        fields = tail.split()
        require(end and prefix.startswith(f"{pid} (") and len(fields) >= 20
                and fields[0] not in ("Z", "X", "x")
                and numbers(fields[19], 1, "process starttime") == (start,),
                "stale or dead process identity")
        status = self.proc_read(fd, "status")
        nspid = tuple(int(n) for n in unique_field(status, "NSpid:").split())
        require(len(nspid) >= 2 and nspid[0] == pid and (not init or nspid[-1] == 1)
                and unique_field(status, "Tgid:") == str(pid), "not the expected LXC process")
        ns = self.namespaces(fd)
        require(ns[0] != INITIAL_PID_NS and ns[1] != INITIAL_CGROUP_NS,
                "process is not in private LXC PID/cgroup namespaces")
        # Reject legacy/hybrid or relative/deleted paths; never normalize away escapes.
        path = self.proc_read(fd, "cgroup").removesuffix("\n")
        require(path.startswith("0::/") and "\n" not in path and not path.endswith(" (deleted)"),
                "expected one live unified cgroup membership")
        return {"pid": pid, "start_ticks": start, "nspid": nspid, "namespaces": ns,
                "path": path_parts(path[3:])}


def read_memory(host, fd, path, *, usage):
    root = path == "/"
    fields = ("max", "high", "current") if usage else ("max", "high")
    result = {"path": path}
    if not root:
        require(host.read(fd, "cgroup.type", host.mounts[1]).strip() == "domain",
                f"not a domain cgroup: {path}")
    for field in fields:
        name = f"memory.{field}"
        value = host.read(fd, name, host.mounts[1], missing_ok=True)
        require(root or value is not None, f"missing {name} at {path}")
        if value is not None:
            value = value.strip()
            if field == "current" or value != "max":
                value = numbers(value, 1, name)[0]
        result[name] = value
    return result


def collect(args):
    """Return a sample or raise if any required host evidence is unverified."""
    boot_id = args.boot_id
    require(re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", boot_id),
            "invalid host boot ID")
    subtree = path_parts(args.lxc_subtree)
    require(subtree, "LXC subtree cannot be the host root")
    init, workload = numbers(args.lxc_init, 2, "LXC init"), numbers(args.workload, 2, "workload")
    require(init[0] > 1 and workload[0] > 1 and init[0] != workload[0], "invalid process PIDs")
    expected_cgroup = numbers(args.workload_cgroup, 3, "workload cgroup ID")
    require(expected_cgroup[2] > 0, "invalid workload cgroup inode")
    started = datetime.now(timezone.utc).isoformat()
    with ExitStack() as stack:
        host = Host(stack)
        host.verify_host(stack)
        boot_path = "sys/kernel/random/boot_id"
        require(host.proc_read(host.proc, boot_path).strip() == boot_id, "host boot ID mismatch")
        init_fd, work_fd = (host.directory(stack, host.proc, str(p[0]), host.mounts[0])
                            for p in (init, workload))
        lxc = host.process(init_fd, init, init=True)
        work = host.process(work_fd, workload)
        require(lxc["namespaces"] == work["namespaces"], "workload and LXC namespaces differ")
        for member in (lxc, work):
            require(member["path"][:len(subtree)] == subtree, "process outside verified LXC subtree")
        init_fds, work_fds = (host.chain(stack, p["path"]) for p in (lxc, work))
        init_ids, work_ids = (list(map(file_id, fds)) for fds in (init_fds, work_fds))
        require(work_ids[-1] == expected_cgroup, "workload cgroup device/inode mismatch")
        require(init_ids[:len(subtree) + 1] == work_ids[:len(subtree) + 1],
                "LXC subtree changed during resolution")
        paths = ["/" + "/".join(work["path"][:i]) for i in range(len(work_fds))]
        chain = [read_memory(host, fd, path, usage=True) for fd, path in zip(work_fds, paths)]
        meminfo = host.proc_read(host.proc, "meminfo")
        available = re.fullmatch(r"([0-9]{1,20})[ \t]+kB", unique_field(meminfo, "MemAvailable:"))
        require(available, "invalid host MemAvailable")
        host_bytes = int(available[1]) * 1024
        for fd, row in zip(work_fds, chain):
            limits = read_memory(host, fd, row["path"], usage=False)
            require(all(row[key] == value for key, value in limits.items()), "cgroup limits changed")
            finite = [row[key] for key in ("memory.max", "memory.high") if isinstance(row[key], int)]
            current = row["memory.current"]
            require(not finite or current is not None, "missing usage for a finite limit")
            row["remaining_bytes"] = min(finite) - current if finite else None
        with ExitStack() as check:
            for member, ids in ((lxc, init_ids), (work, work_ids)):
                require(list(map(file_id, host.chain(check, member["path"]))) == ids,
                        "cgroup ancestry changed")
        require(host.process(init_fd, init, init=True) == lxc and host.process(work_fd, workload) == work,
                "process association changed")
        host.recheck_mounts()

    for member, ids in ((lxc, init_ids), (work, work_ids)):
        member["path"] = "/" + "/".join(member["path"])
        member["cgroup_id"] = ids[-1]
    remaining = min((r["remaining_bytes"] for r in chain if r["remaining_bytes"] is not None), default=None)
    headroom = host_bytes if remaining is None else min(host_bytes, remaining)
    return {"state": "sufficient" if headroom >= THRESHOLD else "proven_insufficient",
            "boot_id": boot_id, "sample_start_utc": started,
            "sample_end_utc": datetime.now(timezone.utc).isoformat(),
            "lxc_subtree": args.lxc_subtree, "lxc_init": lxc, "workload": work, "ancestors": chain,
            "host_mem_available_bytes": host_bytes, "cgroup_remaining_bytes": remaining,
            "headroom_bytes": headroom}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--boot-id", required=True, help="live host boot UUID")
    parser.add_argument("--lxc-init", required=True, help="verified host LXC init PID:START_TICKS")
    parser.add_argument("--lxc-subtree", required=True, help="verified host-absolute LXC payload subtree")
    parser.add_argument("--workload", required=True, help="actual lease holder's host PID:START_TICKS")
    parser.add_argument("--workload-cgroup", required=True, help="live workload cgroup2 MAJOR:MINOR:INODE")
    args = parser.parse_args(argv)
    try:
        result = collect(args)
    except (OSError, ValueError) as exc:
        result = {"state": "unknown", "reason": str(exc)}
    print(json.dumps({"schema": 1, "threshold_bytes": THRESHOLD, **result}, sort_keys=True))
    return {"sufficient": 0, "proven_insufficient": 1, "unknown": 2}[result["state"]]


if __name__ == "__main__":
    sys.exit(main())
