#!/usr/bin/env python3
"""Freeze and run the local reduced QFN quantized-head differential."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
F32_DIR = HERE.with_name("qfn-f32")
ROOT = HERE.parents[3]
# Import qfn-f32's validation and tolerances; its runner has the same filename.
sys.path.insert(0, str(F32_DIR))
from run import ABS, CTX, L2, PIN, REL, SIGNAL, TOKENS, VOCAB, compare, ref_check
from make_heads import write_fixtures

BASE = Path("/tmp/daflash-qfn-f32-evidence.CPuI8S/base.gguf")
BASE_SHA = "bbbca2f60d1e9380e6b586dc6d6a4cc1fd943d3b41286a1cc916188b4fc99c45"
RUNNER = Path("/tmp/daflash-oracle-t37g/repo-native-build/qfn-logits")
RUNNER_SHA = "b15ea93ed623dc583d18dfff52926ad9d0b229becc1ce91f1c71aa2ec6069033"
TEST = "cpu::quant_head_diff::capture_reduced_qfn_quant_head"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(path):
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": sha(raw)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def write_new(path, data):
    with path.open("x") as out:
        out.write(data)


def save_json(path, data):
    write_new(path, json.dumps(data, allow_nan=False, indent=2) + "\n")


def execute(record, command, cwd, stdout, stderr):
    command = list(map(str, command))
    record.update(command=command, cwd=str(cwd), stdout=str(stdout), stderr=str(stderr))
    print(f"(cd {shlex.quote(str(cwd))} && {shlex.join(command)})", flush=True)
    with stdout.open("xb") as out, stderr.open("xb") as err:
        record["status"] = subprocess.run(command, cwd=cwd, stdout=out, stderr=err).returncode
    if record["status"] != 0:
        raise ValueError(f"exit {record['status']}; see {stderr}")


def prepare(base_path, runner):
    directory = Path(tempfile.mkdtemp(prefix="daflash-qfn-quant-head-")).resolve()
    print(f"evidence={directory}", flush=True)
    base_path = base_path.resolve(strict=True)
    runner = runner.resolve(strict=True)
    base = base_path.read_bytes()
    check(sha(base) == BASE_SHA, "unexpected preserved base hash")
    check(identity(runner)["sha256"] == RUNNER_SHA, "unexpected native runner hash")
    count = write_fixtures(directory, base)
    write_new(directory / "PROTOCOL.md", (HERE / "README.md").read_text().split("\n## Observed local run", 1)[0])
    paths = sorted([
        *ROOT.glob("src/**/*.rs"), ROOT / "Cargo.toml", ROOT / "Cargo.lock",
        F32_DIR / "make_gguf.py", F32_DIR / "run.py", HERE / "make_heads.py", Path(__file__).resolve(),
    ])
    source = {str(path): identity(path) for path in paths}
    build = {}
    execute(build, ["cargo", "test", "--offline", "--locked", "--lib", "--no-run",
                    "--message-format=json", "--target-dir", directory / "target"],
            ROOT, directory / "build.jsonl", directory / "build.stderr")
    artifacts = [json.loads(line) for line in (directory / "build.jsonl").read_text().splitlines()]
    binaries = [Path(x["executable"]) for x in artifacts if x.get("executable") and x["profile"]["test"]]
    check(len(binaries) == 1, "expected one Rust libtest executable")
    check(all(identity(Path(p)) == h for p, h in source.items()), "source changed while building")
    paths = [directory / name for name in ("base.gguf", "q8_head.gguf", "identity_head.gguf",
                                             "output.weight.q8_0", "PROTOCOL.md")]
    protocol = {
        "directory": str(directory), "cwd": str(ROOT), "host": platform.platform(),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "rustc": subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, text=True).strip(),
        "upstream_commit": PIN, "base_origin": str(base_path), "candidate": str(binaries[0]), "reference": str(runner),
        "inputs": {str(path): identity(path) for path in [*paths, binaries[0], runner]},
        "source": source, "build": build, "tensor_count": count, "tensors_changed": ["output.weight"],
        "tokens": TOKENS, "positions": list(range(len(TOKENS))), "vocab": VOCAB, "repeats": 2,
        "thresholds": {"component_abs": ABS, "component_rel": REL, "row_rel_l2": L2, "min_span_exclusive": SIGNAL},
        "decision": "prepared has strictly lower relative L2 at every position and pooled over 768 logits",
    }
    path = directory / "protocol.json"
    save_json(path, protocol)
    print(f"frozen: {path} sha256={identity(path)['sha256']}")


def load_vectors(path, width):
    raw = path.read_bytes()
    check(len(raw) == len(TOKENS) * width * 4, f"wrong dump length: {path}")
    rows = list(struct.iter_unpack(f"<{width}f", raw))
    check(all(all(map(math.isfinite, r)) and max(r) - min(r) > SIGNAL for r in rows),
          f"non-finite or low-signal vector: {path}")
    check(len(set(rows)) == len(TOKENS), f"identical position vectors: {path}")
    return rows


def metric(reference, candidate):
    result = compare(reference, candidate)
    for r, c, row in zip(reference, candidate, result["rows"]):
        row["component_violations"] = sum(abs(a - b) > ABS + REL * abs(a) for a, b in zip(r, c))
        row["row_relative_l2_pass"] = row["relative_l2"] <= L2
    rflat, cflat = [list(x for row in rows for x in row) for rows in (reference, candidate)]
    result.update(
        max_abs=max(r["max_abs"] for r in result["rows"]),
        pooled_relative_l2=math.dist(rflat, cflat) / math.hypot(*rflat),
        component_violations=sum(r["component_violations"] for r in result["rows"]),
    )
    return result


def collect(directory, protocol, report):
    check(str(directory) == protocol["directory"], "wrong attempt directory")
    for name, expected in (protocol["source"] | protocol["inputs"]).items():
        check(identity(Path(name)) == expected, f"frozen input changed: {name}")
    expected = [(str(pos), str(id_), str(VOCAB)) for pos, id_ in enumerate(TOKENS)]
    captures = {}
    for engine in ("candidate", "reference"):
        for rep in (1, 2):
            out = directory / f"{engine}.{rep}"
            out.mkdir()
            record = report["captures"][out.name] = {"artifacts": {}}
            if engine == "candidate":
                command = [protocol["candidate"], "--exact", TEST, "--ignored", "--nocapture"]
                streams = {"raw": VOCAB, "prepared": VOCAB, "hidden": 32}
            else:
                command = [protocol["reference"], "--model", directory / "q8_head.gguf", "--ctx", CTX, "--threads", 1,
                           "--tokens", ",".join(map(str, TOKENS)), "--logits", out / "reference.f32le",
                           "--receipt", out / "runner.json"]
                streams = {"reference": VOCAB}
            try:
                execute(record, command, out, out / "stdout", out / "stderr")
            finally:
                record["artifacts"] = {p.name: identity(p) for p in sorted(out.iterdir()) if p.is_file()}
            if engine == "candidate":
                positions = re.findall(r"checked position=(\d+) token=(\d+) raw_bitwise=(\d+)", (out / "stdout").read_text())
                check(positions == expected, f"bad token/position order or incomplete raw replay: {out}")
            else:
                ref_check(out / "runner.json")
                ref_report = json.loads((out / "runner.json").read_text())
                check(ref_report["model"] == str(directory / "q8_head.gguf")
                      and ref_report["logits_file"] == str(out / "reference.f32le"), "reference paths differ")
                log = (out / "stderr").read_text(errors="replace")
                counts = re.findall(r"llama_model_loader: - type\s+(\w+):\s*(\d+) tensors?", log)
                check(dict(counts) == {"f32": str(protocol["tensor_count"] - 1), "q8_0": "1"},
                      f"unexpected upstream tensor mix: {counts}")
                check(re.search(r"^print_info: n_layer\s*= 48$", log, re.M), "expected 48 upstream layers")
            for name, width in streams.items():
                path = out / f"{name}.f32le"
                rows = load_vectors(path, width)
                record[name] = {"minimum_row_span": min(max(r) - min(r) for r in rows)}
                if rep == 1:
                    captures[name] = path
                else:
                    check(path.read_bytes() == captures[name].read_bytes(), f"repeat differs: {name}")
            record["validated"] = True
    report["repeatable_streams"] = list(captures)
    report["bit_exact_raw_vs_step_logits_per_repeat"] = len(TOKENS) * VOCAB
    ref, raw, prepared = (load_vectors(captures[key], VOCAB) for key in ("reference", "raw", "prepared"))
    a, b = metric(ref, raw), metric(ref, prepared)
    report.update(raw_vs_reference=a, prepared_vs_reference=b)
    changes = []
    for pos, (x, y, c, d) in enumerate(zip(a["rows"], b["rows"], raw, prepared)):
        changes.append({"position": pos, "token": TOKENS[pos],
                        "prepared_minus_raw_relative_l2": y["relative_l2"] - x["relative_l2"],
                        "prepared_vs_raw_max_abs": max(abs(f - g) for f, g in zip(c, d))})
    better = sum(row["prepared_minus_raw_relative_l2"] < 0 for row in changes)
    worse = sum(row["prepared_minus_raw_relative_l2"] > 0 for row in changes)
    report.update(prepared_vs_raw=changes, prepared_better_rows=better, prepared_worse_rows=worse,
                  prepared_tied_rows=len(TOKENS) - better - worse)
    return ("improved" if better == len(TOKENS) and b["pooled_relative_l2"] < a["pooled_relative_l2"]
            else "no-consistent-improvement")


def capture(directory):
    path = directory / "protocol.json"
    protocol = json.loads(path.read_text())
    receipt_path = directory / "receipt.json"
    check(not receipt_path.exists(), f"attempt already has a receipt: {directory}")
    report = {"protocol": {"path": str(path), **identity(path)}, "captures": {}}
    try:
        report["verdict"] = collect(directory, protocol, report)
    except (OSError, ValueError, KeyError) as exc:
        report.update(verdict="invalid-capture", error=str(exc))
    save_json(receipt_path, report)
    print(f"{report['verdict']}: {receipt_path} sha256={identity(receipt_path)['sha256']}")
    return 2 if report["verdict"] == "invalid-capture" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    prep = cmds.add_parser("prepare")
    prep.add_argument("--base", type=Path, default=BASE, help="preserved synthetic base.gguf (digest checked)")
    prep.add_argument("--runner", type=Path, default=RUNNER, help="pinned native runner (digest checked)")
    cmds.add_parser("capture").add_argument("attempt", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.base, args.runner)
        return 0
    return capture(args.attempt.resolve(strict=True))


if __name__ == "__main__":
    raise SystemExit(main())
