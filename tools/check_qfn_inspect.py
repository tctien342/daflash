#!/usr/bin/env python3
"""Reusable comparator for one G1 CPU-correctness trial of `daflash inspect`.

Scope: this module holds the *release-agnostic* half of the trial — what the
inspector must print, how to check it, what the guest preflight must satisfy and
how a receipt is shaped. Nothing here pins a binary, a host path or an SSH
target; a caller supplies the release identity. The one-release orchestration
(leasing, upload, ledger) lives with that run's raw receipt, not in the repo.

The trial is a correctness receipt, not a benchmark: one process, one physical
PLE row, no tokens, no throughput.

Ledger constraints
------------------
`tools/bench.py` requires every manifest field to be present, `workload.slots >= 1`
and `workload.output_limit >= 1`. An inspection serves no request and emits no
token, so both are recorded as **admission ceilings, not measured values**, and
the receipt carries `CEILING_NOTE` plus `output_tokens_generated: 0` and
`slots_measured: 0`.

Usage
-----
    python3 tools/check_qfn_inspect.py plan --binary-sha256 <sha> --build <text> --out DIR
    python3 tools/check_qfn_inspect.py parse inspect.stdout     # verdict, exit 0/1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent

# Asset facts, pinned by docs/model-assets.md and an independent bounded header
# inspection — not by any inspector binary's output.
EXPECT = {
    "revision": "f5d175de2cf7f720d45d6064019a81fcf056e986",
    "shards": 4,
    "verified_weight_bytes": 93_672_359_738,
    "tensors": 1224,
    "ple_name": "per_layer_token_embd.weight",
    "ple_ggml_type": 20,               # GGML_TYPE_IQ4_NL
    "ple_shape": [160, 320_001_536],
    "ple_values": 160,
    "ple_row": 0,
    "ple_f32le_sha256":
        "e434adca0a510d646d239c6462b7cac835b0bcd49820bb9ba90ac0006e7774f4",
    "shard_bytes": [10_946_618, 49_604_491_008, 15_256_783_680, 28_800_138_432],
    "vocab": 248_320,
    "merges": 247_587,
    "context_length": 262_144,
    "chat_template_sha256":
        "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
}

MIN_HEADROOM_BYTES = 100 * (1 << 30)
CEILING_NOTE = (
    "workload.slots=1 and workload.output_limit=1 are the positive admission "
    "ceilings that tools/bench.py requires of every manifest; this trial ran one "
    "process, served no request and generated no tokens"
)

def build_manifest(binary_sha256: str, build: str, budget_gib: int,
                   machine: str, runtime: str,
                   harness: str = "tools/check_qfn_inspect.py:"
                                  "g1-inspect-correctness-v2") -> dict:
    """Identity fields only: run times, PIDs, paths and tokens belong elsewhere.

    `machine`, `runtime` and the engine identity come from the caller: a reusable
    comparator must not pin a host or a release.
    """
    return {
        "schema": 1,
        "engine": {
            "binary": f"sha256:{binary_sha256}",
            "build": build,
            "harness": f"{harness}:budget={budget_gib}GiB",
        },
        "model": {
            "weights": (f"qfn-ud-iq4_xs@{EXPECT['revision']}:"
                        f"{EXPECT['shards']}-shards:"
                        f"{EXPECT['verified_weight_bytes']}B:"
                        "sha256-pinned-in-src/assets.rs"),
            "tokenizer_template": (f"vocab={EXPECT['vocab']}:merges={EXPECT['merges']}:"
                                   f"chat_template_sha256="
                                   f"{EXPECT['chat_template_sha256']}"),
            "adapters": "none",
            "context_rope": (f"declared:context_length={EXPECT['context_length']}:"
                             "rope=from-pack-metadata:not-exercised-by-inspect"),
        },
        "environment": {
            "machine": machine,
            "runtime": runtime,
            "topology": "cpu-only-inspection:no-gpu-allocation:no-dma:no-peer-access",
            "placement": "one-foreground-process:no-service-change",
            "power_load": "no-external-load-permitted:service-left-running:"
                          "page-cache-fill-is-a-side-effect",
        },
        "workload": {
            "corpus": "cli:inspect:one-case:no-input-tokens:no-corpus-digest",
            "route": "cli:local-process:no-network",
            "arrival": "single-process-start",
            "slots": 1,           # admission ceiling, not measured concurrency
            "output_limit": 1,    # admission ceiling, zero tokens generated
            "sampling": "none:deterministic:f32le-digest-compare",
        },
        "policy": {
            "quality": "bit-exact:f32le-sha256-equality:no-tolerance",
            "thinking": "not-applicable-cli",
            "speculation": "not-applicable-cli",
            "cache": "cold-process:no-prefix-reuse:no-cache-mutation",
            "tuner": "frozen:none",
        },
        "trial": {
            "kind": "correctness",
            "protocol": "g1-inspect-correctness-v2",
            "seed": 0,
            "replicate": 1,
        },
    }


def manifest_key(manifest: dict) -> str:
    """Reuse the ledger's canonicalisation instead of reimplementing it."""
    sys.path.insert(0, str(TOOLS))
    import bench  # noqa: PLC0415  (import after sys.path is set)
    return bench.manifest_key(manifest)


# ------------------------------------------------------------------- output text
_LINE1 = re.compile(
    r"^revision=(?P<revision>[0-9a-f]{40}) shards=(?P<shards>\d+) "
    r"verified_weight_bytes=(?P<bytes>\d+) tensors=(?P<tensors>\d+)$")
_LINE2 = re.compile(
    r"^native_ple=(?P<name>\S+) ggml_type=(?P<ggml>\d+) "
    r"shape=\[(?P<shape>\d+(?:, \d+)*)\] physical_row=(?P<row>\d+) "
    r"values=(?P<values>\d+) f32le_sha256=(?P<digest>[0-9a-f]{64})$")
_LINE3 = re.compile(r"^pack_verified=(?P<verified>true|false) "
                    r"text_ready=(?P<text_ready>true|false)$")


class InspectOutputError(ValueError):
    """The CLI output does not match the published three-line contract."""


def parse_output(text: str) -> dict:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 3:
        raise InspectOutputError(f"expected 3 output lines, got {len(lines)}")
    first, second, third = (_LINE1.match(lines[0]), _LINE2.match(lines[1]),
                            _LINE3.match(lines[2]))
    if not (first and second and third):
        raise InspectOutputError("output does not match the inspect line contract")
    return {
        "revision": first["revision"],
        "shards": int(first["shards"]),
        "verified_weight_bytes": int(first["bytes"]),
        "tensors": int(first["tensors"]),
        "ple_name": second["name"],
        "ple_ggml_type": int(second["ggml"]),
        "ple_shape": [int(x) for x in second["shape"].split(", ")],
        "ple_row": int(second["row"]),
        "ple_values": int(second["values"]),
        "ple_f32le_sha256": second["digest"],
        "pack_verified": third["verified"] == "true",
        "text_ready": third["text_ready"] == "true",
    }


def compare(parsed: dict, expect: dict | None = None) -> dict:
    """Named checks, each a literal True/False for the ledger."""
    expect = expect or EXPECT
    return {
        "revision_matches_pin": parsed["revision"] == expect["revision"],
        "shard_count_is_four": parsed["shards"] == expect["shards"],
        "verified_weight_bytes_match_pin":
            parsed["verified_weight_bytes"] == expect["verified_weight_bytes"],
        "tensor_count_matches_pin": parsed["tensors"] == expect["tensors"],
        "native_ple_name_matches": parsed["ple_name"] == expect["ple_name"],
        "native_ple_ggml_type_is_iq4_nl":
            parsed["ple_ggml_type"] == expect["ple_ggml_type"],
        "native_ple_shape_matches": parsed["ple_shape"] == expect["ple_shape"],
        "physical_row_is_zero": parsed["ple_row"] == expect["ple_row"],
        "ple_row_value_count_matches":
            parsed["ple_values"] == expect["ple_values"],
        "ple_row0_f32le_digest_matches_independent_reference":
            parsed["ple_f32le_sha256"] == expect["ple_f32le_sha256"],
        "pack_verified_true": parsed["pack_verified"] is True,
        "no_text_ready_claim": parsed["text_ready"] is False,
    }


def preflight_checks(preflight: dict) -> dict:
    """Named gate results as literal booleans, for the receipt."""
    headroom = preflight.get("memory_headroom_bytes")
    basalt = preflight.get("basalt")
    return {
        "guest_memory_headroom_ge_100gib":
            type(headroom) is int and headroom >= MIN_HEADROOM_BYTES,
        "guest_cgroup_admits_trial": preflight.get("cgroup_admits") is True,
        "guest_model_directory_complete": preflight.get("model_complete") is True,
        "guest_no_gpu_compute_process": preflight.get("gpu_compute_apps") == [],
        "guest_no_other_inspector_process": preflight.get("inspector_processes") == [],
        "guest_basalt_stopped": isinstance(basalt, dict)
            and basalt.get("stopped") is True and basalt.get("running") is False
            and basalt.get("pids") == [] and basalt.get("owns_listening_ports") == []
            and basalt.get("port_8100_listening") is False,
    }


def gate(preflight: dict) -> list[str]:
    """Return failed gate names. Missing observations never count as an idle host."""
    return [key for key, ok in preflight_checks(preflight).items() if not ok]


# ---------------------------------------------------------------------- receipt
def build_receipt(key: str, checks: dict, measurements: dict, source: dict,
                  artifacts: list, limitations: dict) -> dict:
    return {
        "key": key,
        "checks": checks,
        "measurements": measurements,
        "ledger_ceilings": CEILING_NOTE,
        "source": source,
        "artifacts": artifacts,
        "limitations": limitations,
    }


def measurement_set(parsed: dict, preflight: dict, budget_gib: int,
                    manifest: dict) -> dict:
    """Observed facts and declared ceilings only — never a timing claim."""
    return {
        "tensors_described": parsed["tensors"],
        "shards_verified": parsed["shards"],
        "verified_weight_bytes": parsed["verified_weight_bytes"],
        "native_ple_physical_row": parsed["ple_row"],
        "native_ple_row_values": parsed["ple_values"],
        "inspect_processes": 1,
        "output_tokens_generated": 0,
        "slots_measured": 0,
        "weight_budget_gib_ceiling": budget_gib,
        "slots_ceiling": manifest["workload"]["slots"],
        "output_limit_ceiling": manifest["workload"]["output_limit"],
        "memory_headroom_bytes_at_preflight": preflight["memory_headroom_bytes"],
    }


def artifact_entry(path: Path, label: str) -> dict:
    data = Path(path).read_bytes()
    return {"label": label, "path": str(path), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def all_checks(parsed: dict, preflight: dict, exit_code: int) -> dict:
    return {"exit_status_zero": exit_code == 0, **compare(parsed),
            **preflight_checks(preflight)}


# -------------------------------------------------------------------------- cli
def cmd_plan(args) -> int:
    manifest = build_manifest(args.binary_sha256, args.build, args.budget_gib,
                              args.machine, args.runtime)
    key = manifest_key(manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"key": key, "manifest": str(out / "manifest.json"),
                      "slots": manifest["workload"]["slots"],
                      "output_limit": manifest["workload"]["output_limit"]}))
    return 0


def cmd_parse(args) -> int:
    text = Path(args.path).read_text(encoding="utf-8")
    try:
        parsed = parse_output(text)
    except InspectOutputError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    checks = compare(parsed)
    print(json.dumps({"ok": all(checks.values()), "parsed": parsed,
                      "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)

    plan = subs.add_parser("plan")
    plan.add_argument("--binary-sha256", required=True)
    plan.add_argument("--build", required=True,
                      help="compiler, flags and target of the measured binary")
    plan.add_argument("--machine", required=True, help="measuring host identity")
    plan.add_argument("--runtime", required=True, help="os/arch/runtime identity")
    plan.add_argument("--budget-gib", type=int, default=88)
    plan.add_argument("--out", required=True)
    plan.set_defaults(func=cmd_plan)

    parse = subs.add_parser("parse")
    parse.add_argument("path")
    parse.set_defaults(func=cmd_parse)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
