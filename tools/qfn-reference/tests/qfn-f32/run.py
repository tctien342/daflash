#!/usr/bin/env python3
"""Run the pinned QFN graph differential offline, with durable local artifacts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import struct
import subprocess
import tempfile

from make_gguf import CTX, TOKENS, VARIANTS, VOCAB, write_models

PIN = "918fe468dbaae80bcdaf975c1b368023f2578ead"
ABS, REL, L2, SIGNAL = 1e-4, 2e-4, 5e-4, 1e-3
TEST = "cpu::f32_diff::capture_reduced_qfn_f32"
SIZE = len(TOKENS) * VOCAB * 4


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def capture(directory, name, command, env=None):
    env = env or {}
    print(shlex.join([*(f"{key}={val}" for key, val in env.items()), *command]), flush=True)
    record = {"command": command, "env": env}
    with (directory / (name + ".stdout")).open("xb") as stdout, (directory / (name + ".stderr")).open("xb") as stderr:
        record["status"] = subprocess.run(command, env=os.environ | env, stdout=stdout, stderr=stderr).returncode
    path = directory / (name + ".f32le")
    raw = path.read_bytes() if path.exists() else b""
    record.update(bytes=len(raw), sha256=sha(raw) if path.exists() else None)
    return record, raw


def read_rows(raw):
    if len(raw) != SIZE:
        raise ValueError(f"expected {SIZE} logit bytes, got {len(raw)}")
    rows = [struct.unpack_from(f"<{VOCAB}f", raw, pos * VOCAB * 4) for pos in range(len(TOKENS))]
    if any(not all(map(math.isfinite, row)) or max(row) - min(row) <= SIGNAL for row in rows) or len(set(rows)) < 2:
        raise ValueError("degenerate or non-finite logits")
    return rows


def ref_check(path):
    actual = json.loads(path.read_text())
    expected = {
        "llama_commit": PIN, "model_arch": "qwen4exp", "n_vocab": VOCAB, "n_ctx": CTX,
        "n_batch": 1, "n_ubatch": 1, "n_seq_max": 1, "threads": 1, "devices": ["CPU"],
        "cpu_only": True, "kv": {"type_k": "f32", "type_v": "f32", "flash_attn": "disabled"},
        "tokens": list(TOKENS), "logits_bytes": SIZE, "exit_code": 0,
        "logits_layout": "f32le, n_vocab per position, token order",
    }
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(f"{path}: expected {key}={value!r}, got {actual[key]!r}")
    if [(row["i"], row["nonfinite"]) for row in actual["positions"]] != [(i, 0) for i in range(len(TOKENS))]:
        raise ValueError(f"{path}: unexpected positions/nonfinite values")


def compare(ref, cand, delta=False):
    first = None
    stats = []
    for pos, (r, c) in enumerate(zip(ref, cand)):
        errs = [abs(a - b) for a, b in zip(r, c)]
        limits = [ABS + REL * abs(a) for a in r]
        vocab = next((i for i, (err, lim) in enumerate(zip(errs, limits)) if err > lim), None)
        rel_l2 = None if delta else math.dist(r, c) / math.hypot(*r)
        row_pass = vocab is None and (delta or rel_l2 <= L2)
        if first is None and not row_pass:
            first = {"position": pos, "token": TOKENS[pos], "vocab_id": vocab, "relative_l2": rel_l2}
            if vocab is not None:
                first.update(reference=r[vocab], candidate=c[vocab], abs_error=errs[vocab], limit=limits[vocab])
        stats.append({"position": pos, "token": TOKENS[pos], "max_abs": max(errs), "relative_l2": rel_l2, "pass": row_pass})
    return {"rows": stats, "passing_rows": sum(row["pass"] for row in stats), "first_mismatch": first}


def difference(rows, base):
    return [tuple(a - b for a, b in zip(x, y)) for x, y in zip(rows, base)]


def run(directory, runner, report):
    report["selftest"], _ = capture(directory, "selftest", [runner, "--selftest"])
    selftest = (directory / "selftest.stdout").read_text().splitlines()
    if report["selftest"]["status"] != 0 or not (
        "device_count=1" in selftest and "gpu_offload_supported=false" in selftest
        and any(line.startswith("device[0]=name=CPU,type=CPU,") for line in selftest)
    ):
        raise ValueError("runner failed CPU-only selftest")
    write_models(directory)
    token_arg = ",".join(map(str, TOKENS))
    clean = True
    for case, tensor in VARIANTS.items():
        model = directory / f"{case}.gguf"
        result = report["cases"][case] = {"model_sha256": sha(model.read_bytes()), "sign_flip": tensor}
        captures = {}
        for engine in ("candidate", "reference"):
            records = result[engine] = []
            for replicate in (1, 2):
                name = f"{case}.{engine}.{replicate}"
                out = str(directory / f"{name}.f32le")
                if engine == "candidate":
                    command = ["cargo", "test", "--offline", "--locked", "--lib", TEST, "--", "--exact", "--ignored", "--nocapture"]
                    env = {"QFN_F32_GGUF": str(model), "QFN_F32_LOGITS": out, "QFN_F32_TOKENS": token_arg}
                else:
                    command = [runner, "--model", str(model), "--ctx", str(CTX), "--threads", "1",
                               "--tokens", token_arg, "--logits", out, "--receipt", str(directory / f"{name}.json")]
                    env = {}
                record, raw = capture(directory, name, command, env)
                records.append(record)
                if record["status"] != 0:
                    if engine == "reference":
                        stderr = (directory / f"{name}.stderr").read_text(errors="replace")
                        first = re.search(r"^.*(?:GGML_ASSERT|GGML_ABORT|error:|fatal error).*$", stderr, re.M)
                        report["blocker"] = {"capture": name, "status": record["status"],
                                             "first_error": first[0] if first else None}
                        return "upstream-stop", 3
                    raise ValueError(f"{name} exited {record['status']}")
                if engine == "reference":
                    ref_check(directory / f"{name}.json")
                if replicate == 1:
                    captures[engine] = raw
                    # Report each engine separately even if the other cannot run.
                    rows = read_rows(raw)
                    result[f"{engine}_signal"] = {"minimum_row_span": min(max(r) - min(r) for r in rows),
                                                   "max_abs": max(abs(x) for row in rows for x in row)}
                elif captures[engine] != raw:
                    raise ValueError(f"{name}: non-deterministic repeat")
        ref, cand = (read_rows(captures[engine]) for engine in ("reference", "candidate"))
        result["direct"] = compare(ref, cand)
        clean &= result["direct"]["first_mismatch"] is None
        if case == "base":
            base_ref, base_cand = ref, cand
        else:
            ref_delta, cand_delta = difference(ref, base_ref), difference(cand, base_cand)
            ref_signal, cand_signal = (max(abs(v) for row in rows for v in row) for rows in (ref_delta, cand_delta))
            result["delta"] = compare(ref_delta, cand_delta, delta=True)
            result["delta"].update(reference_max_abs=ref_signal, candidate_max_abs=cand_signal,
                                   sensitivity_pass=min(ref_signal, cand_signal) > SIGNAL)
            clean &= result["delta"]["first_mismatch"] is None and result["delta"]["sensitivity_pass"]
    return ("parity", 0) if clean else ("mismatch", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="local pinned CPU-only qfn-logits executable")
    args = parser.parse_args()
    runner = args.runner.resolve(strict=True)
    directory = Path(tempfile.mkdtemp(prefix="daflash-qfn-f32-"))
    print(f"evidence={directory}", flush=True)
    report = {"directory": str(directory), "cwd": os.getcwd(), "host": platform.platform(),
              "llama_commit": PIN, "runner_sha256": sha(runner.read_bytes()), "tokens": TOKENS,
              "tolerance": {"abs": ABS, "rel": REL, "relative_l2": L2, "signal": SIGNAL}, "cases": {}}
    try:
        verdict, status = run(directory, str(runner), report)
    except (OSError, ValueError, KeyError) as error:
        report["error"] = str(error)
        verdict, status = "invalid-capture", 2
    report["verdict"] = verdict
    (directory / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(f"{verdict}: {directory / 'receipt.json'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
