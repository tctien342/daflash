#!/usr/bin/env python3
"""Freeze and capture one local synthetic QFN mixed-trunk differential."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FROZEN = (HERE / "f32_protocol.py").is_file()
if not FROZEN:
    sys.path.insert(0, str(HERE.with_name("qfn-f32")))
    import run as f32_protocol
    sys.modules["f32_protocol"] = f32_protocol

from f32_protocol import ABS, CTX, L2, PIN, REL, SIGNAL, TOKENS, VOCAB, ref_check
from fixtures import PROJECTION, UNCHANGED, require, sha, write_fixtures
from score import evaluate, load_rows
from snapshot import build_tree

BASE = Path("/tmp/daflash-qfn-f32-evidence.CPuI8S/base.gguf")
BASE_SHA = "bbbca2f60d1e9380e6b586dc6d6a4cc1fd943d3b41286a1cc916188b4fc99c45"
RUNNER = Path("/tmp/daflash-oracle-t37g/repo-native-build/qfn-logits")
RUNNER_SHA = "b15ea93ed623dc583d18dfff52926ad9d0b229becc1ce91f1c71aa2ec6069033"
TEST = "cpu::quant_gdn_diff::capture_reduced_qfn_quant_gdn"
ARMS = ("rust-twin", "rust-raw", "rust-prepared", "upstream-twin", "upstream-packed")
REPEATS = 2


def identity(path):
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": sha(raw)}


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def spec(command, cwd, env):
    return {"command": list(map(str, command)), "cwd": str(cwd), "env": env}


def execute(plan, record, stdout, stderr):
    record.update(plan, stdout=str(stdout), stderr=str(stderr))
    print(f"(cd {shlex.quote(plan['cwd'])} && {shlex.join(plan['command'])})", flush=True)
    with stdout.open("xb") as out, stderr.open("xb") as err:
        record["status"] = subprocess.run(plan["command"], cwd=plan["cwd"], env=plan["env"],
                                          stdout=out, stderr=err).returncode
    require(record["status"] == 0, f"exit {record['status']}; see {stderr}")


def frozen_commands(directory, candidate, runner, env):
    captures = directory / "captures"
    fixtures = directory / "fixtures"
    candidate_env = {
        **env, "RUST_TEST_THREADS": "1", "QFN_GDN_BASE": str(fixtures / "base.gguf"),
        "QFN_GDN_PACKED": str(fixtures / "packed.gguf"), "QFN_GDN_TWIN": str(fixtures / "twin.gguf"),
    }
    commands = {}
    for rep in range(1, REPEATS + 1):
        for arm in ARMS:
            name = f"{arm}.{rep}"
            out = captures / name
            if arm.startswith("rust-"):
                cmd = [candidate, "--exact", TEST, "--ignored", "--nocapture", "--test-threads=1"]
                commands[name] = spec(cmd, out, {**candidate_env, "QFN_GDN_ARM": arm})
            else:
                model = fixtures / (arm.removeprefix("upstream-") + ".gguf")
                cmd = [runner, "--model", model, "--ctx", CTX, "--threads", 1,
                       "--tokens", ",".join(map(str, TOKENS)), "--logits", out / "logits.f32le",
                       "--receipt", out / "runner.json"]
                commands[name] = spec(cmd, out, env)
    return commands


def prepare(base_path, runner):
    require(not FROZEN, "prepare from the worktree, not the frozen harness")
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "expected native arm64 Mac")
    directory = Path(tempfile.mkdtemp(prefix="daflash-qfn-quant-gdn-", dir="/tmp")).resolve()
    print(f"evidence={directory}", flush=True)
    report = {}
    try:
        base_path = base_path.resolve(strict=True)
        runner = runner.resolve(strict=True)
        base = base_path.read_bytes()
        require(sha(base) == BASE_SHA, "unexpected preserved base hash")
        require(identity(runner)["sha256"] == RUNNER_SHA and os.access(runner, os.X_OK),
                "unexpected or non-executable native runner")
        fixtures = directory / "fixtures"
        fixtures.mkdir()
        (fixtures / "base.gguf").write_bytes(base)
        proof = write_fixtures(fixtures, base)
        require(len(proof["unchanged"]) == UNCHANGED, "incorrect payload proof")
        harness = directory / "harness"
        harness.mkdir()
        for name in ("run.py", "fixtures.py", "score.py", "snapshot.py", "quant_gdn_diff.rs"):
            shutil.copyfile(HERE / name, harness / name)
        f32 = HERE.with_name("qfn-f32")
        shutil.copyfile(f32 / "run.py", harness / "f32_protocol.py")
        shutil.copyfile(f32 / "make_gguf.py", harness / "make_gguf.py")
        (directory / "PROTOCOL.md").write_text(
            (HERE / "README.md").read_text().split("\n## Observed local run", 1)[0])
        root = HERE.parents[3]
        candidate_tree = build_tree(root, directory, harness / "quant_gdn_diff.rs")
        frozen = {str(p.relative_to(directory)): identity(p) for p in sorted(directory.rglob("*")) if p.is_file()}
        inputs = {str(runner): identity(runner), str(base_path): identity(base_path)}
        env = {k: os.environ[k] for k in ("PATH", "HOME", "CARGO_HOME", "RUSTUP_HOME") if k in os.environ}
        tmp = directory / "tmp"
        tmp.mkdir()
        env.update(LC_ALL="C", TMPDIR=str(tmp), CARGO_NET_OFFLINE="true")
        cargo = shutil.which("cargo", path=env["PATH"])
        require(cargo, "Cargo unavailable")
        config = [cargo, "--config", "build.rustflags=[]", "--config", "build.jobs=1"]
        cmd = [*config, "test", "--offline", "--locked", "--lib", "--no-run", "--message-format=json",
               "--target", "aarch64-apple-darwin", "--target-dir", directory / "target"]
        execute(spec(cmd, candidate_tree, env), report, directory / "build.jsonl", directory / "build.stderr")
        artifacts = [json.loads(line) for line in (directory / "build.jsonl").read_text().splitlines()]
        candidates = [Path(a["executable"]) for a in artifacts if a.get("executable") and a["profile"]["test"]]
        require(len(candidates) == 1, "expected a single private test binary")
        candidate = candidates[0]
        require(all(identity(directory / p) == h for p, h in frozen.items()), "scratch files changed during build")
        frozen[str(candidate.relative_to(directory))] = identity(candidate)
        selftest = spec([runner, "--selftest"], directory / "captures/selftest", env)
        protocol = {
            "schema": "qfn-quant-gdn-v1", "directory": str(directory), "source_root": str(root),
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "host": platform.platform(), "macos": platform.mac_ver()[0], "python": sys.version,
            "rustc": subprocess.check_output(["rustc", "-Vv"], cwd=candidate_tree, env=env, text=True).strip(),
            "upstream_commit": PIN, "reused_inputs": inputs, "frozen_files": frozen,
            "fixtures": proof, "tokens": list(TOKENS), "vocab": VOCAB, "context_requested": CTX,
            "repeats": REPEATS, "capture_arms": ARMS, "comparison": {
                "logit_span_exclusive": SIGNAL, "component_abs": ABS, "component_rel": REL, "row_rel_l2": L2,
                "control_delta_max_abs_exclusive": ABS,
                "decision": "All valid; raw==twin bits; twin F32 parity; upstream delta max > ABS; "
                            "prepared direct rel L2 strictly lower all rows and pooled, and pooled delta rel L2 lower",
            },
            "binding": {"entry": TEST, "geometry": "cpu::f32_diff::reduced_config",
                        "loader": "loader::VerifiedShard", "graph": "QfnCpu::bind then QfnCpu::step",
                        "hook": "#[cfg(test)] in cpu::packed::Packed::mv_plane before existing scalar dots",
                        "hook_on": PROJECTION + " only, DType::Q8_0, only rust-prepared arm",
                        "hook_expected_calls_per_token": 1},
            "candidate": str(candidate), "runner": str(runner), "build": report, "selftest": selftest,
            "commands": frozen_commands(directory, candidate, runner, env),
            "core_dump_limit": 0,
        }
        path = directory / "protocol.json"
        write_json(path, protocol)
        print(f"frozen={path} sha256={identity(path)['sha256']}")
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        write_json(directory / "prepare-failed.json", {"error": str(exc), "build": report})
        print(f"prepare blocked: {exc}", file=sys.stderr)
        return 2


def verify_cpu_only(path):
    lines = path.read_text().splitlines()
    require("device_count=1" in lines and "gpu_offload_supported=false" in lines
            and any(x.startswith("device[0]=name=CPU,type=CPU,") for x in lines), "non-CPU runner")


def validate_output(arm, plan, out, rows, record):
    if arm.startswith("rust-"):
        log = (out / "stdout").read_text()
        require(log.count("verified unchanged=1223 metadata=equal exact_twin=2048") == 1,
                "missing loader/twin proof")
        got = re.findall(r"checked position=(\d+) token=(\d+) width=(\d+) prepared_calls=(\d+)", log)
        expected = [(str(pos), str(id_), str(VOCAB), str(int(arm == "rust-prepared")))
                    for pos, id_ in enumerate(TOKENS)]
        require(got == expected, "unexpected Rust positions, IDs, widths or prepared calls")
        record.update(loader_verified_unchanged=UNCHANGED, exact_twin_f32_lanes=2048,
                      prepared_calls_per_token=int(arm == "rust-prepared"))
    else:
        path = out / "runner.json"
        ref_check(path)
        args = plan["command"]
        receipt = json.loads(path.read_text())
        require(receipt["model"] == args[args.index("--model") + 1]
                and receipt["logits_file"] == str(out / "logits.f32le"), "invalid reference paths")
        require(all(row.index(max(row)) == info["greedy"] for row, info in zip(rows, receipt["positions"])),
                "reference dump/receipt argmax disagreement")
        verify_cpu_only(out / "stdout")
        log = (out / "stderr").read_text(errors="replace")
        counts = dict(re.findall(r"llama_model_loader: - type\s+(\w+):\s*(\d+) tensors?", log))
        packed = arm == "upstream-packed"
        expected = {"f32": str(UNCHANGED), "q8_0": "1"} if packed else {"f32": str(UNCHANGED + 1)}
        require(counts == expected, f"wrong upstream dtype inventory: {counts}")
        require(re.search(r"^print_info: n_layer\s*= 48$", log, re.M), "expected 48 upstream layers")
        record["tensor_counts"] = counts
    record["minimum_row_span"] = min(max(row) - min(row) for row in rows)


def capture(directory, protocol_sha):
    require(FROZEN and HERE == directory / "harness", "run capture from the isolated harness")
    path = directory / "protocol.json"
    ident = identity(path)
    require(ident["sha256"] == protocol_sha, "frozen protocol digest differs")
    protocol = json.loads(path.read_text())
    require(protocol["directory"] == str(directory) and protocol["schema"] == "qfn-quant-gdn-v1",
            "wrong frozen attempt")
    got_sha = lambda p: identity(p)["sha256"]
    captures = directory / "captures"
    receipt_path = directory / "receipt.json"
    require(not receipt_path.exists(), "receipt already exists")
    captures.mkdir()
    report = {"protocol": {"path": str(path), **ident}, "captures": {}, "selftest": {}}
    try:
        for p, expected in protocol["reused_inputs"].items():
            require(identity(Path(p)) == expected, f"reused input changed: {p}")
        for p, expected in protocol["frozen_files"].items():
            require(identity(directory / p) == expected, f"frozen file changed: {p}")
        require(got_sha(Path(protocol["runner"])) == RUNNER_SHA
                and got_sha(directory / "fixtures/base.gguf") == BASE_SHA,
                "runner or original fixture pin differs")
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        plan = protocol["selftest"]
        out = Path(plan["cwd"])
        out.mkdir()
        execute(plan, report["selftest"], out / "stdout", out / "stderr")
        verify_cpu_only(out / "stdout")
        streams = {}
        for name, plan in protocol["commands"].items():
            arm, rep = name.rsplit(".", 1)
            out = Path(plan["cwd"])
            out.mkdir()
            record = report["captures"][name] = {}
            try:
                execute(plan, record, out / "stdout", out / "stderr")
                raw = (out / "logits.f32le").read_bytes()
                rows = load_rows(raw)
                validate_output(arm, plan, out, rows, record)
                if rep == "1":
                    streams[arm] = raw
                else:
                    require(raw == streams[arm], f"byte repeat mismatch: {name}")
                record["validated"] = True
            finally:
                record["artifacts"] = {p.name: identity(p) for p in sorted(out.iterdir()) if p.is_file()}
        report["repeatable_streams"] = list(streams)
        report["verdict"] = evaluate(streams, report)
    except (OSError, ValueError, KeyError) as exc:
        report.update(verdict="inconclusive-capture", error=str(exc))
    finally:
        out = captures / "selftest"
        report["selftest"]["artifacts"] = {p.name: identity(p) for p in sorted(out.glob("*")) if p.is_file()}
        write_json(receipt_path, report)
    print(f"{report['verdict']}: {receipt_path} sha256={got_sha(receipt_path)}")
    return {"supports-expectation": 0, "no-consistent-improvement": 1}.get(report["verdict"], 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--base", type=Path, default=BASE)
    prep.add_argument("--runner", type=Path, default=RUNNER)
    cap = sub.add_parser("capture")
    cap.add_argument("attempt", type=Path)
    cap.add_argument("protocol_sha")
    args = parser.parse_args()
    if args.mode == "prepare":
        return prepare(args.base, args.runner)
    return capture(args.attempt.resolve(strict=True), args.protocol_sha)


if __name__ == "__main__":
    sys.exit(main())
