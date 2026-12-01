#!/usr/bin/env python3
"""DEV-01: audit a local release candidate's target and direct startup linkage."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct

DARWIN = "aarch64-apple-darwin"
MUSL = "x86_64-unknown-linux-musl"
TARGETS = {DARWIN: ("mach-o64", "arm64"), MUSL: ("elf64", "x86_64")}

ELF_HEADER = struct.Struct("<16sHHIQQQI6H")
ELF_PROGRAM = struct.Struct("<II6Q")
ELF_DYNAMIC = struct.Struct("<qQ")
MACH_HEADER = struct.Struct("<8I")
LC_REQ_DYLD = 0x80000000
MACH_DYLIB_REQUIRED = {0xC, LC_REQ_DYLD | 0x1F, LC_REQ_DYLD | 0x23}
MACH_DYLIB_WEAK = LC_REQ_DYLD | 0x18
# Known required dyld commands that do not declare a dylib load.
MACH_OTHER_REQUIRED = {LC_REQ_DYLD | n for n in (0x1C, 0x22, 0x28, 0x33, 0x34)}
GPU_LIBRARY = re.compile(r"(?:lib)?(?:cuda|cudart|cublas(?:lt)?|vulkan)(?:[.-]|$)", re.I)


class Unsupported(ValueError):
    """No trustworthy observation for the checked metadata."""


@dataclass
class Observation:
    format: str
    arch: str
    executable: bool
    platform: str | None
    interpreter: str | None
    required_libraries: list[str]
    weak_libraries: list[str]


def check(condition, message):
    if not condition:
        raise Unsupported(message)


def c_string(data, start, end):
    check(0 <= start < end <= len(data), "invalid string range")
    stop = data.find(b"\0", start, end)
    check(stop > start, "empty or unterminated metadata string")
    return os.fsdecode(data[start:stop])


def elf_file_offset(loads, address, size):
    offsets = {off + address - va for off, va, filesz in loads
               if va <= address and address + size <= va + filesz}
    check(len(offsets) == 1, "ELF dynamic metadata is not uniquely file-backed")
    return offsets.pop()


def elf_dynamic(data, offset, size, loads):
    check(size > 0 and size % ELF_DYNAMIC.size == 0, "invalid ELF dynamic table size")
    needed = []
    strings = {}
    pie = False
    for tag, value in ELF_DYNAMIC.iter_unpack(memoryview(data)[offset:offset + size]):
        if tag == 0:  # DT_NULL
            break
        if tag == 1:  # DT_NEEDED
            needed.append(value)
        elif tag in (5, 10):  # DT_STRTAB, DT_STRSZ
            check(tag not in strings, "duplicate ELF dynamic string table field")
            strings[tag] = value
        elif tag == 0x6FFFFFFB:  # DT_FLAGS_1 / DF_1_PIE
            pie |= bool(value & 0x08000000)
        elif tag in (0x7FFFFFFD, 0x7FFFFFFF, 0x6FFFFEFB, 0x6FFFFEFC):
            # DT_AUXILIARY, DT_FILTER, DT_DEPAUDIT, DT_AUDIT use other loader paths.
            raise Unsupported("unsupported ELF dynamic loader directive")
    else:
        raise Unsupported("unterminated ELF dynamic table")
    if not needed:
        return [], pie
    check(5 in strings and 10 in strings, "missing ELF dynamic string table")
    addr, length = strings[5], strings[10]
    start = elf_file_offset(loads, addr, length)
    return [c_string(data, start + index, start + length) for index in needed], pie


def inspect_elf(data):
    check(len(data) >= ELF_HEADER.size, "truncated ELF header")
    ident, kind, machine, version, entry, phoff, _, _, ehsize, entsize, count, _, _, _ = (
        ELF_HEADER.unpack_from(data))
    check(ident[4:7] == b"\x02\x01\x01" and version == 1,
          "only little-endian ELF64 v1 is supported")
    arch = {62: "x86_64", 183: "arm64"}.get(machine, f"elf-machine-{machine}")
    if kind not in (2, 3):  # ET_EXEC, ET_DYN
        return Observation("elf64", arch, False, None, None, [], [])
    check(ident[7] in (0, 3), "unsupported ELF OS ABI")
    check(ehsize == ELF_HEADER.size and entsize == ELF_PROGRAM.size and 0 < count < 0xFFFF,
          "unsupported ELF program-header layout")
    end = phoff + count * entsize
    check(ehsize <= phoff and end <= len(data), "invalid ELF program-header range")
    loads = []
    executable_entry = False
    interpreter = dynamic = None
    for ptype, flags, off, va, _, filesz, memsz, _ in ELF_PROGRAM.iter_unpack(
            memoryview(data)[phoff:end]):
        if ptype not in (1, 2, 3):  # PT_LOAD, PT_DYNAMIC, PT_INTERP
            continue
        check(off + filesz <= len(data), "truncated ELF segment")
        if ptype == 1:
            check(filesz <= memsz, "invalid ELF load segment size")
            loads.append((off, va, filesz))
            executable_entry |= bool(flags & 1 and va <= entry < va + filesz)
        elif ptype == 2:
            check(dynamic is None, "duplicate ELF dynamic table")
            dynamic = (off, va, filesz)
        else:
            check(interpreter is None, "duplicate ELF interpreter")
            interpreter = c_string(data, off, off + filesz)
    check(loads, "ELF has no load segment")
    required, pie = [], False
    if dynamic is not None:
        off, va, size = dynamic
        check(elf_file_offset(loads, va, size) == off, "inconsistent ELF dynamic-table offset")
        required, pie = elf_dynamic(data, off, size, loads)
    executable = bool(entry and executable_entry and (kind == 2 or pie or interpreter))
    return Observation("elf64", arch, executable, None, interpreter, required, [])


def inspect_macho(data):
    check(len(data) >= MACH_HEADER.size, "truncated Mach-O header")
    _, cpu, subtype, kind, count, size, _, _ = MACH_HEADER.unpack_from(data)
    arch = {0x01000007: "x86_64", 0x0100000C: "arm64"}.get(cpu, f"macho-cpu-{cpu}")
    if arch == "arm64" and (subtype & 0xFFFFFF) not in (0, 1):
        arch = f"arm64-subtype-{subtype & 0xFFFFFF}"
    executable = kind == 2  # MH_EXECUTE
    offset = MACH_HEADER.size
    end = offset + size
    check(end <= len(data) and count <= size // 8, "invalid Mach-O load-command range")
    required, weak = [], []
    platform = interpreter = None
    for _ in range(count):
        check(offset + 8 <= end, "truncated Mach-O load command")
        cmd, length = struct.unpack_from("<II", data, offset)
        stop = offset + length
        check(length >= 8 and length % 8 == 0 and stop <= end,
              "invalid Mach-O load command size")
        if cmd in MACH_DYLIB_REQUIRED or cmd == MACH_DYLIB_WEAK:
            check(length >= 24, "truncated Mach-O dylib command")
            name, timestamp = struct.unpack_from("<II", data, offset + 8)
            check(timestamp != 0x1A741800, "unsupported Mach-O dylib-use encoding")
            check(name >= 24, "invalid Mach-O dylib name offset")
            library = c_string(data, offset + name, stop)
            (weak if cmd == MACH_DYLIB_WEAK else required).append(library)
        elif cmd == 0xE:  # LC_LOAD_DYLINKER
            check(interpreter is None and length >= 16, "invalid Mach-O dyld command")
            name, = struct.unpack_from("<I", data, offset + 8)
            check(name >= 12, "invalid Mach-O dyld name offset")
            interpreter = c_string(data, offset + name, stop)
        elif cmd in (0x32, 0x24, 0x25, 0x2F, 0x30):  # Build/version-min commands.
            check(platform is None, "ambiguous Mach-O platform")
            if cmd == 0x32:
                check(length >= 24, "truncated Mach-O build version")
                identity, _, _, tools = struct.unpack_from("<4I", data, offset + 8)
                check(24 + tools * 8 == length, "invalid Mach-O build version size")
                platform = {1: "macos", 2: "ios"}.get(identity, f"apple-platform-{identity}")
            else:
                check(length == 16, "invalid Mach-O minimum-version command")
                platform = {0x24: "macos", 0x25: "ios", 0x2F: "tvos", 0x30: "watchos"}[cmd]
        elif cmd in (0x10, 0x20, 0x27) or (cmd & LC_REQ_DYLD and cmd not in MACH_OTHER_REQUIRED):
            # Legacy prebound/lazy dylib loads, dyld environment, or new required commands.
            raise Unsupported(f"unsupported Mach-O loader command 0x{cmd:x}")
        offset = stop
    check(offset == end, "unconsumed Mach-O load-command bytes")
    check(not executable or platform is not None, "Mach-O platform is not declared")
    return Observation("mach-o64", arch, executable, platform, interpreter, required, weak)


def inspect(data):
    if data.startswith(b"\x7fELF"):
        return inspect_elf(data)
    if data.startswith(b"\xcf\xfa\xed\xfe"):
        return inspect_macho(data)
    raise Unsupported("unrecognized format; expected little-endian ELF64 or thin Mach-O64")


def static_reasons(target, observed):
    checks = []
    expected = TARGETS[target]
    actual = observed.format, observed.arch
    if actual != expected:
        checks.append(f"target_mismatch: expected {'/'.join(expected)}, got {'/'.join(actual)}")
    if not observed.executable:
        checks.append("not_an_executable_image")
    if observed.format == "mach-o64":
        if observed.platform != "macos":
            checks.append(f"platform_mismatch: expected macos, got {observed.platform}")
        for name in observed.required_libraries:
            *directories, basename = name.split("/")
            frameworks = (part for part in directories if part.lower().endswith(".framework"))
            if any(GPU_LIBRARY.match(part) for part in (basename, *frameworks)):
                checks.append(f"required_optional_gpu_library: {name}")
    else:
        if observed.interpreter is not None:
            checks.append(f"elf_interpreter: {observed.interpreter}")
        checks.extend(f"elf_dynamic_dependency: {name}" for name in observed.required_libraries)
    return checks


def read_artifact(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise OSError("artifact is not a regular file")
    # Nonblocking open also avoids getting stuck if a FIFO replaces the file after stat.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise OSError("artifact is not a regular file")
        data = stream.read()
        after = os.fstat(fd)
    if len(data) != before.st_size or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise OSError("artifact changed while being read")
    return data


def audit(path, target):
    report = {
        "requested_target": target,
        "artifact": {"path": str(path), "identity": None},
        "observed": None,
        "scope": {
            "kind": "static_direct_startup_linkage",
            "artifact_executed": False,
            "not_assessed": ["build_provenance", "linux_libc_identity", "loader_compatibility",
                             "transitive_or_runtime_loads", "clean_cpu_only_startup",
                             "device_discovery", "model_serving", "numerical_parity", "performance"],
        },
    }
    try:
        data = read_artifact(path)
    except OSError as error:
        report["static_audit"] = {"status": "unavailable", "reasons": [error.strerror or str(error)]}
        return 2, report
    report["artifact"]["identity"] = {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    try:
        observed = inspect(data)
    except Unsupported as error:
        report["static_audit"] = {"status": "unsupported", "reasons": [str(error)]}
        return 2, report
    report["observed"] = asdict(observed)
    reasons = static_reasons(target, observed)
    report["static_audit"] = {"status": "fail" if reasons else "pass", "reasons": reasons}
    return int(bool(reasons)), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=TARGETS)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    code, report = audit(args.artifact, args.target)
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
