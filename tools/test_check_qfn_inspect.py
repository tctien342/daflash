"""Tests for the reusable `daflash inspect` correctness comparator.

No guest, no release binary and no model shards are touched: these cover the
parsing, comparison, gate policy and receipt shaping that decide whether a single
physical trial is evidence or noise. Release identity is supplied by the caller,
so the tests pin their own.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import bench
import check_qfn_inspect as harness

TOOLS = Path(__file__).resolve().parent
BINARY_SHA = "5949bd76959ffbe67b9ce4d09fa53f281119c8646b2f0b774ff34617b6909004"
BUILD = "cargo build --release --offline --locked --target x86_64-unknown-linux-musl"
MACHINE = "nvidia-guest@192.0.2.30:single-host"
RUNTIME = "linux:x86_64:static-pie:python3-for-ledger-and-preflight"


def golden_output(**overrides):
    """The three-line contract, rendered from the pinned asset expectations."""
    expect = dict(harness.EXPECT)
    expect.update({k: v for k, v in overrides.items() if k in harness.EXPECT})
    shape = ", ".join(str(d) for d in expect["ple_shape"])
    return (
        f"revision={expect['revision']} shards={expect['shards']} "
        f"verified_weight_bytes={expect['verified_weight_bytes']} "
        f"tensors={expect['tensors']}\n"
        f"native_ple={expect['ple_name']} ggml_type={expect['ple_ggml_type']} "
        f"shape=[{shape}] physical_row={expect['ple_row']} "
        f"values={expect['ple_values']} "
        f"f32le_sha256={expect['ple_f32le_sha256']}\n"
        "pack_verified=true text_ready=false\n")


def clean_preflight(**overrides):
    preflight = {
        "memory_headroom_bytes": 200 << 30,
        "cgroup_admits": True,
        "cgroup": {"unlimited": True},
        "model_complete": True,
        "model_shards": [{"filename": "s.gguf", "matches_pin": True}],
        "gpu_compute_apps": [],
        "inspector_processes": [],
        "basalt": {"running": False, "pids": [], "owns_listening_ports": [],
                   "port_8100_listening": False, "stopped": True},
        "nvidia": {"present": True, "gpus": [], "compute_apps": []},
    }
    preflight.update(overrides)
    return preflight


class ManifestTest(unittest.TestCase):
    def manifest(self, digest=BINARY_SHA, build=BUILD, budget=88):
        return harness.build_manifest(digest, build, budget, MACHINE, RUNTIME)

    def test_manifest_satisfies_the_shared_ledger_schema(self):
        manifest = self.manifest()
        # bench.manifest_key is the authority: it validates every field group and
        # the numeric minima, so a passing call is the schema check itself.
        self.assertEqual(len(harness.manifest_key(manifest)), 64)
        self.assertGreaterEqual(manifest["workload"]["slots"], 1)
        self.assertGreaterEqual(manifest["workload"]["output_limit"], 1)
        self.assertGreaterEqual(manifest["trial"]["replicate"], 1)
        self.assertGreaterEqual(manifest["trial"]["seed"], 0)
        self.assertEqual(manifest["trial"]["kind"], "correctness")

    def test_ceilings_are_declared_as_ceilings_not_results(self):
        workload = self.manifest()["workload"]
        self.assertEqual((workload["slots"], workload["output_limit"]), (1, 1))
        # The note cannot live in the manifest: bench.manifest_key rejects unknown
        # fields, so it is structural in the receipt and documented in the module.
        self.assertIn("admission ceilings", harness.CEILING_NOTE)
        self.assertIn("generated no tokens", harness.CEILING_NOTE)
        self.assertIn("admission ceilings", harness.__doc__)

    def test_key_is_stable_and_identity_sensitive(self):
        first = harness.manifest_key(self.manifest())
        self.assertEqual(first, harness.manifest_key(self.manifest()))
        self.assertNotEqual(first, harness.manifest_key(self.manifest(digest="0" * 64)))
        self.assertNotEqual(first, harness.manifest_key(self.manifest(budget=96)))

    def test_caller_supplies_release_identity(self):
        # The reusable module must not pin a binary, a host path or an SSH target.
        text = json.dumps(self.manifest())
        self.assertIn(BINARY_SHA, text)
        self.assertIn("x86_64-unknown-linux-musl", text)
        self.assertIn(MACHINE, text)
        module = Path(harness.__file__).read_text(encoding="utf-8")
        for forbidden in ("/var/tmp", "root@", "ssh ", "/local/private-path"):
            self.assertNotIn(forbidden, module)

    def test_missing_field_is_rejected_by_the_ledger_schema(self):
        manifest = self.manifest()
        del manifest["policy"]["cache"]
        with self.assertRaises(ValueError):
            bench.manifest_key(manifest)

    def test_manifest_carries_no_run_specific_identity(self):
        text = json.dumps(self.manifest()).lower()
        for forbidden in ("/var/tmp", "/tmp/", "\"pid\"", "owner", "2026-"):
            self.assertNotIn(forbidden, text)


class ParseTest(unittest.TestCase):
    def test_parses_the_published_contract(self):
        parsed = harness.parse_output(golden_output())
        self.assertEqual(parsed["revision"], harness.EXPECT["revision"])
        self.assertEqual(parsed["ple_shape"], [160, 320_001_536])
        self.assertEqual(parsed["ple_f32le_sha256"],
                         harness.EXPECT["ple_f32le_sha256"])
        self.assertFalse(parsed["text_ready"])
        self.assertTrue(parsed["pack_verified"])

    def test_single_dimension_shape_and_blank_lines_still_parse(self):
        text = golden_output(ple_shape=[160])
        self.assertEqual(harness.parse_output("\n" + text)["ple_shape"], [160])

    def test_rejects_wrong_line_count(self):
        for text in ("", golden_output().splitlines()[0],
                     golden_output() + "extra=1\n"):
            with self.assertRaises(harness.InspectOutputError):
                harness.parse_output(text)

    def test_rejects_field_reordering_and_retitled_keys(self):
        with self.assertRaises(harness.InspectOutputError):
            harness.parse_output(golden_output().replace("tensors=", "tensor_count="))
        reordered = golden_output().splitlines()
        reordered[0] = ("revision=%s verified_weight_bytes=%d shards=%d tensors=%d"
                        % (harness.EXPECT["revision"],
                           harness.EXPECT["verified_weight_bytes"],
                           harness.EXPECT["shards"], harness.EXPECT["tensors"]))
        with self.assertRaises(harness.InspectOutputError):
            harness.parse_output("\n".join(reordered))

    def test_rejects_short_digest_and_malformed_numbers(self):
        for patch in ((f"f32le_sha256={harness.EXPECT['ple_f32le_sha256']}",
                       "f32le_sha256=e434adca"),
                      ("shards=4", "shards=four")):
            with self.assertRaises(harness.InspectOutputError):
                harness.parse_output(golden_output().replace(*patch))

    def test_uppercase_digest_is_not_canonical(self):
        with self.assertRaises(harness.InspectOutputError):
            harness.parse_output(
                golden_output(ple_f32le_sha256=harness.EXPECT["ple_f32le_sha256"].upper()))


class CompareTest(unittest.TestCase):
    def test_golden_output_satisfies_every_check(self):
        checks = harness.compare(harness.parse_output(golden_output()))
        self.assertEqual(len(checks), 12)
        self.assertTrue(all(checks.values()), checks)

    def test_each_identity_field_is_independently_load_bearing(self):
        cases = {
            "revision_matches_pin": {"revision": "0" * 40},
            "shard_count_is_four": {"shards": 3},
            "verified_weight_bytes_match_pin":
                {"verified_weight_bytes": harness.EXPECT["verified_weight_bytes"] - 1},
            "tensor_count_matches_pin": {"tensors": 1223},
            "native_ple_name_matches": {"ple_name": "per_layer_model_proj.weight"},
            "native_ple_ggml_type_is_iq4_nl": {"ple_ggml_type": 8},
            "native_ple_shape_matches": {"ple_shape": [160, 320_001_446]},
            "physical_row_is_zero": {"ple_row": 1},
            "ple_row_value_count_matches": {"ple_values": 320},
            "ple_row0_f32le_digest_matches_independent_reference":
                {"ple_f32le_sha256": "0" * 64},
        }
        for name, mutation in cases.items():
            checks = harness.compare(harness.parse_output(golden_output(**mutation)))
            self.assertFalse(checks[name], f"{name} did not react to {mutation}")

    def test_data_with_the_historical_q8_0_ple_layout_is_rejected(self):
        # The Basalt replacement used a Q8_0 PLE table; this pack must not.
        checks = harness.compare(harness.parse_output(
            golden_output(ple_ggml_type=8, ple_shape=[160, 320_001_446])))
        self.assertFalse(checks["native_ple_ggml_type_is_iq4_nl"])
        self.assertFalse(checks["native_ple_shape_matches"])

    def test_text_ready_true_is_a_hard_failure(self):
        text = golden_output().replace("text_ready=false", "text_ready=true")
        checks = harness.compare(harness.parse_output(text))
        self.assertFalse(checks["no_text_ready_claim"])
        self.assertFalse(all(checks.values()))

    def test_pack_verified_false_is_a_hard_failure(self):
        text = golden_output().replace("pack_verified=true", "pack_verified=false")
        self.assertFalse(harness.compare(harness.parse_output(text))["pack_verified_true"])

    def test_compare_honours_an_alternative_expectation_set(self):
        expect = dict(harness.EXPECT, tensors=1)
        checks = harness.compare(harness.parse_output(golden_output()), expect)
        self.assertFalse(checks["tensor_count_matches_pin"])


class GateTest(unittest.TestCase):
    def test_clean_preflight_admits_the_trial(self):
        self.assertEqual(harness.gate(clean_preflight()), [])

    def test_blocks_below_one_hundred_gib_headroom(self):
        reasons = harness.gate(clean_preflight(
            memory_headroom_bytes=(100 << 30) - 1))
        self.assertTrue(any("headroom" in r for r in reasons))

    def test_blocks_when_cgroup_limit_excludes_the_trial(self):
        self.assertTrue(any("cgroup" in r for r in
                            harness.gate(clean_preflight(cgroup_admits=False))))

    def test_blocks_on_incomplete_snapshot_and_gpu_work(self):
        reasons = harness.gate(clean_preflight(
            model_complete=False,
            model_shards=[{"filename": "a", "matches_pin": False}]))
        self.assertTrue(any("directory_complete" in r for r in reasons))
        reasons = harness.gate(clean_preflight(
            gpu_compute_apps=["1234, python, 1 MiB"]))
        self.assertTrue(any("gpu_compute" in r for r in reasons))

    def test_blocks_any_running_basalt(self):
        serving = clean_preflight(basalt={
            "running": True, "pids": [4242], "owns_listening_ports": [8100],
            "port_8100_listening": True, "stopped": False})
        self.assertTrue(any("basalt" in r for r in harness.gate(serving)))
        idle = clean_preflight(basalt={
            "running": True, "pids": [4242], "owns_listening_ports": [9000],
            "port_8100_listening": False, "stopped": False})
        self.assertIn("guest_basalt_stopped", harness.gate(idle))

    def test_an_engine_process_blocks_before_work(self):
        # The detector must key on the executable, never on a path substring:
        # a harness whose own directory is named daflash-* must not self-match.
        checks = harness.preflight_checks(
            clean_preflight(inspector_processes=[{"pid": 7, "exe": "/opt/daflash"}]))
        self.assertFalse(checks["guest_no_other_inspector_process"])
        self.assertIn("guest_no_other_inspector_process", harness.gate(
            clean_preflight(inspector_processes=[{"pid": 7, "exe": "/opt/daflash"}])))

    def test_missing_or_untyped_observations_block(self):
        for field in ("gpu_compute_apps", "inspector_processes", "basalt",
                      "memory_headroom_bytes", "cgroup_admits", "model_complete"):
            with self.subTest(field=field):
                data = clean_preflight()
                del data[field]
                self.assertTrue(harness.gate(data))
                self.assertTrue(harness.gate(clean_preflight(**{field: "unknown"})))

    def test_preflight_checks_are_named_booleans(self):
        checks = harness.preflight_checks(clean_preflight())
        self.assertTrue(all(checks.values()))
        self.assertTrue(all(isinstance(v, bool) for v in checks.values()))
        self.assertFalse(harness.preflight_checks(
            clean_preflight(cgroup_admits=False))["guest_cgroup_admits_trial"])

    def test_all_checks_fails_a_non_zero_exit(self):
        parsed = harness.parse_output(golden_output())
        good = harness.all_checks(parsed, clean_preflight(), 0)
        self.assertTrue(all(good.values()))
        self.assertFalse(harness.all_checks(parsed, clean_preflight(), 1)["exit_status_zero"])


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        self.manifest = harness.build_manifest(BINARY_SHA, BUILD, 88, MACHINE, RUNTIME)
        self.key = harness.manifest_key(self.manifest)
        self.parsed = harness.parse_output(golden_output())

    def receipt(self, preflight=None, exit_code=0, parsed=None):
        preflight = preflight or clean_preflight()
        parsed = parsed or self.parsed
        return harness.build_receipt(
            self.key,
            harness.all_checks(parsed, preflight, exit_code),
            harness.measurement_set(parsed, preflight, 88, self.manifest),
            {"release": {"binary_sha256": BINARY_SHA}, "owner": "test"},
            [],
            {"not_claimed": ["throughput", "latency", "text readiness"]})

    def test_receipt_is_accepted_by_the_ledger_evidence_rules(self):
        receipt = self.receipt()
        self.assertEqual(receipt["key"], self.key)
        # bench.py rejects any check that is not literally True.
        self.assertTrue(receipt["checks"])
        self.assertTrue(all(v is True for v in receipt["checks"].values()))
        self.assertTrue(receipt["measurements"])

    def test_measurements_make_no_performance_claim(self):
        text = json.dumps(self.receipt()["measurements"]).lower()
        for forbidden in ("tok/s", "tokens_per_second", "latency", "ttft",
                          "throughput", "duration_ms", "elapsed"):
            self.assertNotIn(forbidden, text)
        measurements = self.receipt()["measurements"]
        self.assertEqual(measurements["output_tokens_generated"], 0)
        self.assertEqual(measurements["slots_measured"], 0)
        self.assertEqual(measurements["slots_ceiling"], 1)
        self.assertEqual(measurements["output_limit_ceiling"], 1)

    def test_failed_checks_cannot_be_finished(self):
        receipt = self.receipt(preflight=clean_preflight(cgroup_admits=False))
        self.assertFalse(all(v is True for v in receipt["checks"].values()))
        receipt = self.receipt(exit_code=5)
        self.assertFalse(all(v is True for v in receipt["checks"].values()))

    def test_receipt_never_carries_a_reservation_token(self):
        def keys(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    yield key
                    yield from keys(value)
            elif isinstance(node, list):
                for item in node:
                    yield from keys(item)
        self.assertEqual({"token", "token_hash"} & set(keys(self.receipt())), set())
        self.assertIn("admission ceilings", self.receipt()["ledger_ceilings"])

    def test_artifacts_are_content_addressed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inspect.stdout"
            path.write_text(golden_output())
            entry = harness.artifact_entry(path, "inspect.stdout")
            self.assertEqual(entry["bytes"], len(golden_output().encode()))
            self.assertEqual(entry["sha256"],
                             hashlib.sha256(golden_output().encode()).hexdigest())


class CliTest(unittest.TestCase):
    """The CLI is the integration surface; exercise it as a subprocess."""

    def cli(self, *args, expect=0):
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, str(TOOLS / "check_qfn_inspect.py"), *args],
            text=True, capture_output=True)
        self.assertEqual(result.returncode, expect, result.stderr)
        return result

    def test_plan_prints_the_ledger_key_for_a_written_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.cli("plan", "--binary-sha256", BINARY_SHA,
                              "--build", BUILD, "--machine", MACHINE,
                              "--runtime", RUNTIME, "--out", directory)
            printed = json.loads(result.stdout)
            manifest = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(printed["key"], harness.manifest_key(manifest))
            self.assertEqual(printed["key"], harness.manifest_key(manifest))
            self.assertEqual((printed["slots"], printed["output_limit"]), (1, 1))

    def test_parse_returns_zero_for_the_contract_and_one_for_a_violation(self):
        with tempfile.TemporaryDirectory() as directory:
            good = Path(directory) / "good.txt"
            good.write_text(golden_output())
            result = self.cli("parse", str(good))
            self.assertTrue(json.loads(result.stdout)["ok"])
            bad = Path(directory) / "bad.txt"
            bad.write_text(golden_output().replace("text_ready=false",
                                                   "text_ready=true"))
            result = self.cli("parse", str(bad), expect=1)
            self.assertFalse(json.loads(result.stdout)["ok"])


class ExpectationIntegrityTest(unittest.TestCase):
    """The pinned asset expectations must be internally consistent."""

    def test_weight_total_equals_sum_of_pinned_shards(self):
        self.assertEqual(harness.EXPECT["verified_weight_bytes"],
                         sum(harness.EXPECT["shard_bytes"]))
        self.assertEqual(len(harness.EXPECT["shard_bytes"]),
                         harness.EXPECT["shards"])

    def test_ple_row_is_one_contiguous_iq4_nl_row(self):
        width = harness.EXPECT["ple_shape"][0]
        self.assertEqual(harness.EXPECT["ple_values"], width)
        blocks, block_bytes = 32, 18          # QK4_NL, block_iq4_nl
        self.assertEqual(width % blocks, 0)
        self.assertEqual(width // blocks * block_bytes, 90)

    def test_frozen_inspection_compared_the_independent_row_digest(self):
        receipt = (Path(__file__).resolve().parents[1] / "docs" / "evidence" /
                   "g1-20261129" / "inspect.json")
        evidence = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertIs(evidence["checks"]["ple_row0_f32le_digest_matches_independent_reference"], True)
        self.assertEqual(evidence["measurements"]["native_ple_row_values"], 160)


if __name__ == "__main__":
    unittest.main()
