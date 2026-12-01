#!/usr/bin/env python3
"""Replay the original Mac quant-dot receipt with its exported synthetic bytes."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(bundle, receipt):
    if not __debug__:
        raise RuntimeError("this receipt checker requires Python assertions")
    manifest_bytes = (bundle / "manifest.json").read_bytes()
    receipt_bytes = receipt.read_bytes()
    assert sha(manifest_bytes) == "dfef6e2c470d1b86e94c2d5ca54ea2cbace3bae653002f988e6cbdadabffe6e9"
    assert sha(receipt_bytes) == "9f02683998362dbccb884a3d581aa89987373fd5a7f434db67d17f80a6887bd8"
    manifest = json.loads(manifest_bytes)
    original = json.loads(receipt_bytes)
    assert original["controls_ok"]
    assert manifest["format"] == "qfn-quant-dot-vectors/1"
    assert manifest["pin"]["commit"] == original["llama_commit"]
    assert manifest["host"] == {"os": original["host_os"], "caps": original["host_caps"]}
    data_path = bundle / "vectors.bin"
    data = data_path.read_bytes()
    assert len(data) == manifest["vectors"]["bytes"]
    assert sha(data) == manifest["vectors"]["sha256"]
    assert manifest["counts"]["vectors"] == 50
    assert manifest["counts"]["types"] == len(manifest["types"]) == 10

    lines = []
    for dtype, old_dtype in zip(manifest["types"], original["types"]):
        for key in ("type", "vec_dot_type", "n", "blck", "type_size", "weight_packed_sha256"):
            assert dtype[key] == old_dtype[key], key
        assert len(dtype["cases"]) == len(old_dtype["cases"]) == 5
        for case, old in zip(dtype["cases"], old_dtype["cases"]):
            assert case["case"] == old["case"]
            fields = [old_dtype["type_id"], case["case"], dtype["n"]]
            for key, digest in [
                ("weights", dtype["weight_packed_sha256"]),
                ("act", old["act_sha256"]),
                ("act_q", old["act_q_sha256"]),
            ]:
                offset, size = case[key]["offset"], case[key]["len"]
                assert 0 <= offset <= offset + size <= len(data)
                assert sha(data[offset:offset + size]) == case[key]["sha256"] == digest
                fields.extend([offset, size])
            up = case["expected_upstream"]
            assert float(format(up, ".9g")) == old["upstream"]
            fields.append(up)
            for key in ("dot_f32_f64", "dot_deq_f64"):
                assert case["expected_" + key] == old[key]
                fields.append(old[key])
            lines.append("\t".join(map(str, fields)))

    assert len(lines) == 50
    with tempfile.TemporaryDirectory(prefix="daflash-activation-") as tmp:
        cases = Path(tmp) / "cases.tsv"
        cases.write_text("\n".join(lines) + "\n", encoding="ascii")
        test_name = "kernels::activation::tests::replay::replay_mac_quant_dot"
        run = subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--lib", test_name,
             "--", "--exact", "--ignored", "--nocapture"],
            cwd=Path(__file__).resolve().parents[3],
            env={
                **os.environ,
                "QDOT_BIN": str(data_path.resolve()),
                "QDOT_CASES": str(cases),
            },
            check=True, stdout=subprocess.PIPE, text=True,
        )
        sys.stdout.write(run.stdout)
        # Cargo also exits successfully when a filter selects zero tests.
        if f"test {test_name} ... ok" not in run.stdout.splitlines():
            raise RuntimeError("the prepared-input replay test did not execute")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
