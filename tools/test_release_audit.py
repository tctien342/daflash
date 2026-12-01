"""DEV-01 release audit CLI tests; fixtures are metadata, never executed."""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("release_audit.py")
DARWIN = "aarch64-apple-darwin"
MUSL = "x86_64-unknown-linux-musl"
CPU_ARM64 = 0x0100000C
LC_LOAD_DYLIB = 0xC
LC_LOAD_WEAK_DYLIB = 0x80000018
LC_REEXPORT_DYLIB = 0x8000001F


def dylib(command, name):
    path = name.encode() + b"\0"
    path += b"\0" * (-len(path) % 8)
    return struct.pack("<6I", command, 24 + len(path), 24, 0, 0, 0) + path


def macho(*loads, cpu=CPU_ARM64, platform=1, kind=2):
    if platform is not None:
        loads = (struct.pack("<6I", 0x32, 24, platform, 0, 0, 0), *loads)
    commands = b"".join(loads)
    return struct.pack("<8I", 0xFEEDFACF, cpu, 0, kind, len(loads),
                       len(commands), 0, 0) + commands


def elf(*, machine=62, interpreter=None, needed=None, terminated=True, strtab=704, pie=True):
    """A sectionless ELF64 ET_DYN image with nonidentity VA-to-file mapping."""
    image = bytearray(768)
    base = 0x400000
    if interpreter is not None:
        image[512:512 + len(interpreter)] = interpreter
    dynamics = [(0x6FFFFFFB, 0x08000000)] if pie else []  # DT_FLAGS_1 / DF_1_PIE
    if needed is not None:
        image[704:704 + len(needed)] = needed
        dynamics += [(1, 0), (5, base + strtab), (10, len(needed))]
    dynamics += [(0, 0)] if terminated else [(30, 0)]
    for index, entry in enumerate(dynamics):
        struct.pack_into("<qQ", image, 576 + index * 16, *entry)
    headers = [(1, 5, 0, base, 0, len(image), len(image), 4096),
               (2, 6, 576, base + 576, 0, len(dynamics) * 16, len(dynamics) * 16, 8)]
    if interpreter is not None:
        headers.append((3, 4, 512, base + 512, 0, len(interpreter), len(interpreter), 1))
    ident = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    struct.pack_into("<16sHHIQQQI6H", image, 0, ident, 3, machine, 1, base + 256, 64,
                     0, 0, 64, 56, len(headers), 0, 0, 0)
    for index, row in enumerate(headers):
        struct.pack_into("<II6Q", image, 64 + index * 56, *row)
    return bytes(image)


class ReleaseAuditTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifact = Path(directory.name) / "candidate with spaces"

    def audit(self, target, payload=None):
        if payload is not None:
            self.artifact.write_bytes(payload)
        run = subprocess.run([sys.executable, "-B", SCRIPT, "--target", target, self.artifact],
                             capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(run.stderr, "", run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["requested_target"], target)
        self.assertEqual(report["artifact"]["path"], str(self.artifact))
        self.assertFalse(report["scope"]["artifact_executed"])
        self.assertIn("clean_cpu_only_startup", report["scope"]["not_assessed"])
        if payload is not None:
            self.assertEqual(report["artifact"]["identity"], {
                "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload),
            })
            self.assertEqual(self.artifact.read_bytes(), payload)
        return run.returncode, report

    def test_darwin_arm64_with_system_dependency_and_weak_optional_load(self):
        code, result = self.audit(DARWIN, macho(
            dylib(LC_LOAD_DYLIB, "/usr/lib/libSystem.B.dylib"),
            dylib(LC_LOAD_WEAK_DYLIB, "@rpath/libvulkan.1.dylib"),
        ))
        self.assertEqual(code, 0)
        observed = result["observed"]
        self.assertEqual((observed["format"], observed["arch"], observed["platform"]),
                         ("mach-o64", "arm64", "macos"))
        self.assertEqual(observed["required_libraries"], ["/usr/lib/libSystem.B.dylib"])
        self.assertEqual(observed["weak_libraries"], ["@rpath/libvulkan.1.dylib"])
        self.assertEqual(result["static_audit"]["status"], "pass")

    def test_required_macos_gpu_libraries_fail_including_reexports(self):
        for command, path in (
            (LC_LOAD_DYLIB, "/Library/Frameworks/CUDA.framework/Versions/A/CUDA"),
            (LC_LOAD_DYLIB, "@rpath/libCuBlasLt.12.dylib"),
            (LC_LOAD_DYLIB, "@rpath/libcudart.12.dylib"),
            (LC_REEXPORT_DYLIB, "@rpath/libvulkan.1.dylib"),
        ):
            with self.subTest(path=path):
                code, result = self.audit(DARWIN, macho(dylib(command, path)))
                self.assertEqual(code, 1)
                self.assertEqual(result["observed"]["required_libraries"], [path])
                self.assertEqual(result["static_audit"]["reasons"],
                                 [f"required_optional_gpu_library: {path}"])

    def test_macos_wrong_machine_and_ios_same_machine_fail(self):
        for options, observation, value in (
            ({"cpu": 0x01000007}, "arch", "x86_64"),
            ({"platform": 2}, "platform", "ios"),
        ):
            with self.subTest(options=options):
                code, result = self.audit(DARWIN, macho(**options))
                self.assertEqual(code, 1)
                self.assertEqual(result["observed"][observation], value)
                self.assertEqual(result["static_audit"]["status"], "fail")

    def test_sectionless_elf_static_pie_does_not_mistake_pt_dynamic_for_dependency(self):
        code, result = self.audit(MUSL, elf())
        self.assertEqual(code, 0)
        observed = result["observed"]
        self.assertEqual((observed["format"], observed["arch"]), ("elf64", "x86_64"))
        self.assertIsNone(observed["interpreter"])
        self.assertEqual(observed["required_libraries"], [])
        self.assertIn("linux_libc_identity", result["scope"]["not_assessed"])

    def test_elf_fails_for_interp_or_needed_independently(self):
        path = "/lib/ld-musl-x86_64.so.1"
        cases = [({"interpreter": path.encode() + b"\0"}, "interpreter", path,
                  f"elf_interpreter: {path}")]
        cases += [({"needed": name.encode() + b"\0"}, "required_libraries", [name],
                   f"elf_dynamic_dependency: {name}") for name in ("libc.so.6", "libcuda.so.1")]
        for options, observed_key, value, reason in cases:
            with self.subTest(options=options):
                code, result = self.audit(MUSL, elf(**options))
                self.assertEqual(code, 1)
                self.assertEqual(result["observed"][observed_key], value)
                self.assertEqual(result["static_audit"], {"status": "fail", "reasons": [reason]})

    def test_target_mismatch_does_not_erase_identity_or_observation(self):
        for target, payload, format_, arch in (
            (MUSL, macho(), "mach-o64", "arm64"),
            (DARWIN, elf(), "elf64", "x86_64"),
            (MUSL, elf(machine=183), "elf64", "arm64"),
        ):
            with self.subTest(target=target, format=format_, arch=arch):
                code, result = self.audit(target, payload)
                self.assertEqual(code, 1)
                observed = result["observed"]
                self.assertEqual((observed["format"], observed["arch"]), (format_, arch))
                self.assertEqual(result["static_audit"]["status"], "fail")

    def test_dylib_and_shared_object_are_not_executable_images(self):
        for target, payload in ((DARWIN, macho(kind=6)), (MUSL, elf(pie=False))):
            with self.subTest(target=target):
                code, result = self.audit(target, payload)
                self.assertEqual(code, 1)
                self.assertFalse(result["observed"]["executable"])
                self.assertEqual(result["static_audit"]["reasons"], ["not_an_executable_image"])

    def test_unsupported_or_malformed_metadata_never_passes_even_with_identity(self):
        for target, payload in (
            (DARWIN, b"not executable"),
            (DARWIN, macho(platform=None)),
            (DARWIN, b"\xca\xfe\xba\xbe" + b"\0" * 16),  # Universal container.
            (DARWIN, macho()[:40]),
            (DARWIN, macho(dylib(LC_LOAD_DYLIB, "libcuda.so")[:-8])),
            (DARWIN, macho(struct.pack("<II", 0x8000FFFE, 8))),
            (MUSL, elf()[:100]),
            (MUSL, elf(terminated=False)),
            (MUSL, elf(needed=b"libcuda.so.1\0", strtab=4096)),
            (MUSL, elf(needed=b"libcuda.so.1")),
        ):
            with self.subTest(target=target, prefix=payload[:8], length=len(payload)):
                code, result = self.audit(target, payload)
                self.assertEqual(code, 2)
                self.assertIsNone(result["observed"])
                self.assertEqual(result["static_audit"]["status"], "unsupported")
                self.assertTrue(result["static_audit"]["reasons"])

    def test_missing_artifact_has_no_identity_and_is_unavailable(self):
        code, result = self.audit(DARWIN)
        self.assertEqual(code, 2)
        self.assertIsNone(result["artifact"]["identity"])
        self.assertIsNone(result["observed"])
        self.assertEqual(result["static_audit"]["status"], "unavailable")

    def test_fifo_is_unavailable_without_waiting_for_a_writer(self):
        os.mkfifo(self.artifact)
        code, result = self.audit(DARWIN)
        self.assertEqual(code, 2)
        self.assertEqual(result["static_audit"]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
