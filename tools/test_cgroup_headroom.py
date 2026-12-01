"""Exercise the collector with an in-memory kernel-file fixture, not live RAM."""

from contextlib import ExitStack, redirect_stdout
import errno
from io import StringIO
import json
import os
import posixpath
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cgroup_headroom as probe


GIB = 1024**3
BOOT = "12345678-9abc-def0-1234-56789abcdef0"
SUBTREE = "/lxc/100/payload"
PARENT = "/sys/fs/cgroup/lxc/100"
LEAF = PARENT + "/payload/work"
MEMINFO = "/proc/meminfo"
MOUNTINFO = "/proc/500/mountinfo"
WORK_PROC = "/proc/102"
PROC_MOUNT = "31 20 0:41 / /proc rw - proc proc rw\n"
CG_MOUNT = "32 20 0:42 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n"
ARGV = ["--boot-id", BOOT, "--lxc-init", "101:1010", "--lxc-subtree", SUBTREE,
        "--workload", "102:1020", "--workload-cgroup", "0:42:105"]


class KernelFiles:
    """Simulate read-only descriptors, proc links and fdinfo mount IDs."""

    def __init__(self):
        self.nodes = {}
        self.links = {"/proc/self": "500"}
        self.fds = {}
        self.next_fd = 3
        for path in ("/proc", "/proc/1", "/proc/500", "/proc/101", WORK_PROC):
            self.add(path)
        for path in ("/proc/1", "/proc/500", "/proc/101", WORK_PROC):
            host = path in ("/proc/1", "/proc/500")
            self.add(path + "/ns")
            ids = (0xEFFFFFFC, 0xEFFFFFFB, 4026531841) if host else (780, 781, 782)
            for kind, ns_id in zip(("pid", "cgroup", "mnt"), ids):
                self.links[f"{path}/ns/{kind}"] = f"{kind}:[{ns_id}]"
        for pid, member, path in ((101, 1, SUBTREE + "/init.scope"), (102, 77, SUBTREE + "/work")):
            base = f"/proc/{pid}"
            self.add(base + "/stat", f"{pid} (lease ) name\ncontains space) S "
                     + "0 " * 18 + f"{pid * 10} 0\n")
            self.add(base + "/status", f"Tgid:\t{pid}\nNSpid:\t{pid}\t{member}\n")
            self.add(base + "/cgroup", f"0::{path}\n")
        self.add("/proc/sys/kernel/random/boot_id", BOOT + "\n")
        self.add(MOUNTINFO, PROC_MOUNT + CG_MOUNT)
        self.add(MEMINFO, "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\n")
        root = "/sys/fs/cgroup"
        for i, name in enumerate(("", "/lxc", "/lxc/100", SUBTREE, SUBTREE + "/init.scope",
                                  SUBTREE + "/work"), start=100):
            path = root + name
            self.add(path, ino=i)
            if name and not name.endswith("init.scope"):
                self.add(path + "/cgroup.type", "domain\n")
                self.add(path + "/memory.max", "max\n")
                self.add(path + "/memory.high", "max\n")
                self.add(path + "/memory.current", "0\n")
        self.add(root + "/cgroup.controllers", "cpu memory\n")
        self.add(PARENT + "/memory.max", f"{128 * GIB}\n")
        self.add(PARENT + "/memory.current", f"{20 * GIB}\n")

    def add(self, path, data=None, *, mount=None, ino=None):
        proc = path.startswith("/proc")
        self.nodes[path] = SimpleNamespace(data=data, mount=mount or (31 if proc else 32),
                                           dev=os.makedev(0, 41 if proc else 42),
                                           ino=ino or (1000 + len(self.nodes)))

    def resolve(self, path, dir_fd):
        return path if dir_fd is None else posixpath.join(self.fds[dir_fd].path, path)

    def open(self, path, flags, *, dir_fd=None):
        valid_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        assert flags in (valid_flags, valid_flags | os.O_DIRECTORY)
        path = self.resolve(path, dir_fd)
        if path in self.links:
            raise OSError(errno.ELOOP, "refused symlink", path)
        node = self.nodes.get(path)
        if node is None and path.startswith("/proc/500/fdinfo/"):
            target = self.fds[int(path.rsplit("/", 1)[1])].node
            self.add(path, f"mnt_id:\t{target.mount}\n")
            node = self.nodes.pop(path)
        if node is None:
            raise FileNotFoundError(errno.ENOENT, "fixture file missing", path)
        assert bool(flags & os.O_DIRECTORY) == (node.data is None), path
        data = node.data.pop(0) if isinstance(node.data, list) and len(node.data) > 1 else node.data
        if isinstance(data, list):
            data = data[0]
        fd = self.next_fd
        self.next_fd += 1
        self.fds[fd] = SimpleNamespace(node=node, path=path, data=data.encode() if data else b"")
        return fd

    def read(self, fd, count):
        opened = self.fds[fd]
        data, opened.data = opened.data[:count], opened.data[count:]
        return data

    def fstat(self, fd):
        node = self.fds[fd].node
        return SimpleNamespace(st_dev=node.dev, st_ino=node.ino,
                               st_mode=stat.S_IFDIR if node.data is None else stat.S_IFREG)

    def readlink(self, path, *, dir_fd):
        return self.links[self.resolve(path, dir_fd)]

    def close(self, fd):
        del self.fds[fd]

    def call(self, argv=ARGV):
        with ExitStack() as stack:
            stack.enter_context(patch.object(probe.sys, "platform", "linux"))
            stack.enter_context(patch.object(probe.os, "getpid", return_value=500))
            for name in ("open", "read", "fstat", "readlink", "close"):
                stack.enter_context(patch.object(probe.os, name, getattr(self, name)))
            output = stack.enter_context(redirect_stdout(StringIO()))
            rc = probe.main(argv)
        assert not self.fds
        return rc, json.loads(output.getvalue())


class HeadroomTest(unittest.TestCase):
    def assert_unknown(self, fixture, reason, argv=ARGV):
        code, row = fixture.call(argv)
        self.assertEqual((code, row["state"]), (2, "unknown"))
        self.assertIn(reason, row["reason"])
        self.assertNotIn("headroom_bytes", row)

    def test_verified_host_and_true_root(self):
        code, row = KernelFiles().call()
        self.assertEqual((code, row["state"]), (0, "sufficient"))
        self.assertEqual(row["threshold_bytes"], 100 * GIB)
        self.assertEqual(row["host_mem_available_bytes"], 120 * GIB)
        self.assertEqual(row["headroom_bytes"], 108 * GIB)
        self.assertEqual(row["cgroup_remaining_bytes"], 108 * GIB)
        self.assertEqual(row["workload"]["cgroup_id"], [0, 42, 105])
        self.assertEqual(row["lxc_init"]["path"], SUBTREE + "/init.scope")
        self.assertEqual(row["workload"]["path"], SUBTREE + "/work")
        self.assertEqual([r["path"] for r in row["ancestors"]],
                         ["/", "/lxc", "/lxc/100", SUBTREE, SUBTREE + "/work"])
        self.assertEqual(row["ancestors"][0], {"path": "/", "memory.current": None,
                         "memory.max": None, "memory.high": None, "remaining_bytes": None})

    def test_only_host_available_when_no_finite_limit(self):
        fixture = KernelFiles()
        fixture.add(PARENT + "/memory.max", "max\n")
        code, row = fixture.call()
        self.assertEqual((code, row["headroom_bytes"], row["cgroup_remaining_bytes"]),
                         (0, 120 * GIB, None))

    def test_ancestor_max_and_high_threshold_boundaries(self):
        for limit in ("max", "high"):
            for delta in (0, -1):
                with self.subTest(limit=limit, delta=delta):
                    fixture = KernelFiles()
                    fixture.add(PARENT + "/memory." + limit, f"{120 * GIB + delta}\n")
                    fixture.add(LEAF + "/memory.current", f"{3 * GIB}\n")
                    code, row = fixture.call()
                    self.assertEqual((code, row["state"]),
                                     (1, "proven_insufficient") if delta else (0, "sufficient"))
                    self.assertEqual(row["headroom_bytes"], 100 * GIB + delta)
                    parent, leaf = row["ancestors"][2], row["ancestors"][-1]
                    self.assertEqual(parent["remaining_bytes"], 100 * GIB + delta)
                    self.assertIsNone(leaf["remaining_bytes"])

    def test_host_available_boundary(self):
        for kib, expected in ((100 * GIB // 1024, 0), (100 * GIB // 1024 - 1, 1)):
            with self.subTest(kib=kib):
                fixture = KernelFiles()
                fixture.add(MEMINFO, f"MemAvailable: {kib} kB\n")
                code, row = fixture.call()
                self.assertEqual((code, row["headroom_bytes"]), (expected, kib * 1024))

    def test_leaf_limit_and_over_usage_never_credit_cache(self):
        fixture = KernelFiles()
        fixture.add(LEAF + "/memory.high", f"{2 * GIB}\n")
        fixture.add(LEAF + "/memory.current", f"{3 * GIB}\n")
        fixture.add(LEAF + "/memory.stat", f"file {3 * GIB}\ninactive_file {3 * GIB}\n")
        code, row = fixture.call()
        self.assertEqual((code, row["state"], row["headroom_bytes"]),
                         (1, "proven_insufficient", -GIB))

    def test_missing_fields_at_ancestor_or_leaf(self):
        for name in ("memory.current", "memory.max", "memory.high"):
            for group in (PARENT, LEAF):
                with self.subTest(name=name, group=group):
                    fixture = KernelFiles()
                    del fixture.nodes[group + "/" + name]
                    self.assert_unknown(fixture, f"missing {name}")

    def test_incomplete_or_malformed_chain_is_unknown_even_when_host_is_below(self):
        for path, data, reason in ((PARENT + "/memory.current", "max\n", "invalid memory.current"),
                                   (PARENT + "/memory.high", "1 kB\n", "invalid memory.high"),
                                   (PARENT + "/cgroup.type", "threaded\n", "not a domain"),
                                   ("/sys/fs/cgroup/memory.max", "0\n", "missing usage")):
            with self.subTest(path=path):
                fixture = KernelFiles()
                fixture.add(MEMINFO, "MemAvailable: 1 kB\n")
                fixture.add(path, data)
                self.assert_unknown(fixture, reason)

    def test_missing_or_malformed_host_available(self):
        for data in ("MemFree: 1 kB\n", "MemAvailable: 1 B\n", "MemAvailable: 125829120 kB",
                     "MemAvailable: 125829120 kB\nMemAvailable: 1 kB\n"):
            with self.subTest(data=data):
                fixture = KernelFiles()
                fixture.add(MEMINFO, data)
                self.assert_unknown(fixture, "MemAvailable" if data.endswith("\n") else "incomplete")

    def test_hidden_wrong_or_stacked_mount(self):
        for mount, reason in ((CG_MOUNT.replace("0:42 / /sys", "0:42 /lxc/100 /sys"), "partial"),
                              (CG_MOUNT.replace("cgroup2", "tmpfs"), "wrong"),
                              (CG_MOUNT * 2, "stacked"), ("", "missing"),
                              (CG_MOUNT.replace("0:42", "0:43"), "outside")):
            with self.subTest(mount=mount):
                fixture = KernelFiles()
                fixture.add(MOUNTINFO, PROC_MOUNT + mount)
                self.assert_unknown(fixture, reason)

    def test_overmounted_ancestor_or_kernel_file_even_on_same_device(self):
        for path in (PARENT, LEAF + "/memory.high", MEMINFO):
            with self.subTest(path=path):
                fixture = KernelFiles()
                fixture.nodes[path].mount = 90
                self.assert_unknown(fixture, "outside the verified mount")

    def test_overmounted_proc_bootstrap_metadata(self):
        for target in ("/proc/500", MOUNTINFO, "/proc/500/fdinfo", "/proc/500/fdinfo/3"):
            with self.subTest(target=target):
                fixture = KernelFiles()
                fixture.add(MOUNTINFO, PROC_MOUNT + CG_MOUNT
                            + f"33 31 0:41 /fixture {target} rw - proc proc rw\n")
                self.assert_unknown(fixture, "overmounted caller proc metadata")

    def test_wrong_or_stale_identity(self):
        for option, value, reason in (("--boot-id", "00000000-0000-0000-0000-000000000000", "boot ID"),
                                      ("--lxc-init", "101:1011", "stale"),
                                      ("--workload", "102:1021", "stale"),
                                      ("--workload-cgroup", "0:42:104", "device/inode"),
                                      ("--workload-cgroup", "0:43:105", "device/inode")):
            with self.subTest(option=option, value=value):
                argv = ARGV.copy()
                argv[argv.index(option) + 1] = value
                self.assert_unknown(KernelFiles(), reason, argv)

    def test_supervisor_cgroup_and_wrong_subtree(self):
        fixture = KernelFiles()
        # The supervisor is a different member of the same LXC, not the workload.
        fixture.add(WORK_PROC + "/cgroup", f"0::{SUBTREE}/init.scope\n")
        self.assert_unknown(fixture, "device/inode")
        for path in ("/", "/lxc/1000/payload/work", SUBTREE + "x/work"):
            for proc in ("/proc/101", WORK_PROC):
                with self.subTest(path=path, proc=proc):
                    fixture = KernelFiles()
                    fixture.add(proc + "/cgroup", f"0::{path}\n")
                    self.assert_unknown(fixture, "outside verified LXC subtree")

    def test_cgroup_escapes_or_extra_hierarchy(self):
        for path in (SUBTREE + "/../work", SUBTREE + "//work", "/../outside"):
            with self.subTest(path=path):
                fixture = KernelFiles()
                fixture.add(WORK_PROC + "/cgroup", f"0::{path}\n")
                self.assert_unknown(fixture, "noncanonical cgroup path")
        fixture = KernelFiles()
        fixture.links[LEAF] = PARENT
        self.assert_unknown(fixture, "refused symlink")
        fixture = KernelFiles()
        fixture.add(WORK_PROC + "/cgroup", f"2:memory:/a\n0::{SUBTREE}/work\n")
        self.assert_unknown(fixture, "one live unified cgroup")

    def test_wrong_workload_or_host_namespace(self):
        for path, target, reason in ((WORK_PROC + "/ns/pid", "pid:[123]", "namespaces differ"),
                                     (WORK_PROC + "/ns/cgroup", "cgroup:[123]", "namespaces differ"),
                                     ("/proc/500/ns/cgroup", "cgroup:[123]", "initial host"),
                                     ("/proc/500/ns/pid", "pid:[123]", "initial host"),
                                     ("/proc/500/ns/mnt", "mnt:[123]", "initial host")):
            with self.subTest(path=path):
                fixture = KernelFiles()
                fixture.links[path] = target
                self.assert_unknown(fixture, reason)

    def test_dead_lease_process(self):
        fixture = KernelFiles()
        fixture.add(WORK_PROC + "/stat", "102 (lease) Z " + "0 " * 18 + "1020 0\n")
        self.assert_unknown(fixture, "stale or dead process identity")

    def test_association_or_limits_changed_during_sample(self):
        fixture = KernelFiles()
        fixture.add(WORK_PROC + "/cgroup", [f"0::{SUBTREE}/work\n", f"0::{SUBTREE}/init.scope\n"])
        self.assert_unknown(fixture, "process association changed")
        fixture = KernelFiles()
        fixture.add(PARENT + "/memory.high", ["max\n", f"{GIB}\n"])
        self.assert_unknown(fixture, "cgroup limits changed")


if __name__ == "__main__":
    unittest.main()
