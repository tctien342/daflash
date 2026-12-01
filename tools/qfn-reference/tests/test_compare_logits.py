#!/usr/bin/env python3
"""Tests for compare_logits.py: gates, malformed artifacts, zero-norm and JSON strictness.

Run from the repository root:
    python3 -B -m unittest discover -s tools/qfn-reference/tests -p 'test_*.py'
"""
from __future__ import annotations

import array
import contextlib
import io
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

TOOL = pathlib.Path(__file__).resolve().parent.parent / "compare_logits.py"
PYTHON = sys.executable


def f32(values) -> bytes:
    return array.array("f", values).tobytes()


def write(path: pathlib.Path, rows, n_vocab: int) -> pathlib.Path:
    with open(path, "wb") as handle:
        for row in rows:
            assert len(row) == n_vocab, (len(row), n_vocab)
            handle.write(f32(row))
    return path


def run(*args) -> subprocess.CompletedProcess:
    return subprocess.run([PYTHON, "-B", str(TOOL), *map(str, args)], capture_output=True, text=True)


def base_rows(n_vocab=8, positions=12):
    rows = []
    for position in range(positions):
        rows.append([0.1 * ((position + i) % 7) - 0.3 for i in range(n_vocab)])
    return rows


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.dir.name)
        self.n_vocab = 8
        self.rows = base_rows(self.n_vocab)
        self.reference = write(self.root / "ref.f32le", self.rows, self.n_vocab)

    def tearDown(self):
        self.dir.cleanup()

    def candidate(self, name="cand.f32le", rows=None):
        return write(self.root / name, rows if rows is not None else self.rows, self.n_vocab)

    def test_identical_artifact_passes(self):
        result = run(self.reference, self.candidate(), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pass=True", result.stdout)

    def test_close_artifact_passes(self):
        rows = [[value + 1e-5 for value in row] for row in self.rows]
        result = run(self.reference, self.candidate(rows=rows), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_large_deviation_fails_the_gate(self):
        rows = [[value + 0.2 for value in row] for row in self.rows]
        result = run(self.reference, self.candidate(rows=rows), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("pass=False", result.stdout)

    def test_greedy_flip_fails(self):
        rows = [list(row) for row in self.rows]
        rows[3][0] = max(rows[3]) + 1.0
        result = run(self.reference, self.candidate(rows=rows), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("greedy_agree_all_non_fragile=False", result.stdout)

    def test_fragile_greedy_flip_is_reported_not_failed(self):
        rows = [list(row) for row in self.rows]
        # A near-tie at the top of position 2, with the candidate's two best values swapped.
        rows[2] = [-1.0] * self.n_vocab
        rows[2][0] = 1.0
        rows[2][1] = 1.0 - 1e-6
        reference = write(self.root / "fragile-ref.f32le", rows, self.n_vocab)
        candidate = [list(row) for row in rows]
        candidate[2][0], candidate[2][1] = candidate[2][1], candidate[2][0]
        out = self.root / "fragile.json"
        result = run(reference, self.candidate(rows=candidate), "--n-vocab", self.n_vocab, "--json", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pass=True", result.stdout)
        receipt = json.loads(out.read_text())
        self.assertTrue(receipt["rows"][2]["tie_fragile"])
        self.assertFalse(receipt["rows"][2]["greedy_checked"])
        self.assertTrue(receipt["rows"][2]["row_pass"])

    def test_zero_norm_reference_is_invalid_not_a_gate_failure(self):
        rows = [list(row) for row in self.rows]
        rows[5] = [0.0] * self.n_vocab
        reference = write(self.root / "zero-ref.f32le", rows, self.n_vocab)
        out = self.root / "receipt.json"
        result = run(reference, self.candidate(), "--n-vocab", self.n_vocab, "--json", out)
        self.assertEqual(result.returncode, 3, result.stderr)
        receipt = json.loads(out.read_text())
        self.assertEqual(receipt["rows"][5]["verdict"], "zero_norm_reference")
        self.assertFalse(receipt["summary"]["pass"])
        self.assertNotIn("NaN", out.read_text())
        self.assertNotIn("Infinity", out.read_text())

    def test_zero_norm_candidate_is_invalid(self):
        rows = [list(row) for row in self.rows]
        rows[1] = [0.0] * self.n_vocab
        result = run(self.reference, self.candidate(rows=rows), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("zero_norm_candidate", result.stdout)

    def test_non_finite_candidate_is_invalid(self):
        rows = [list(row) for row in self.rows]
        rows[0][0] = math.inf
        rows[0][1] = math.nan
        result = run(self.reference, self.candidate(rows=rows), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("non_finite_candidate", result.stdout)

    def test_partial_row_is_malformed(self):
        path = self.root / "short.f32le"
        path.write_bytes(self.reference.read_bytes()[:-3])
        result = run(self.reference, path, "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("not a whole number of rows", result.stderr)

    def test_wrong_position_count_is_invalid(self):
        short = write(self.root / "eleven.f32le", self.rows[:-1], self.n_vocab)
        result = run(self.reference, short, "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("protocol expects 12", result.stderr)

    def test_expect_positions_override_is_honoured(self):
        short = write(self.root / "eleven.f32le", self.rows[:-1], self.n_vocab)
        result = run(self.reference, short, "--n-vocab", self.n_vocab, "--expect-positions", 11)
        self.assertEqual(result.returncode, 3, result.stderr)  # reference still has 12
        both = run(short, short, "--n-vocab", self.n_vocab, "--expect-positions", 11)
        self.assertEqual(both.returncode, 0, both.stderr)

    def test_n_vocab_below_two_is_usage_error(self):
        for value in ("0", "1", "-8", "not-a-number"):
            result = run(self.reference, self.candidate(), "--n-vocab", value)
            self.assertEqual(result.returncode, 2, (value, result.stderr))
            self.assertIn("--n-vocab", result.stderr)

    def test_summary_top1_uses_absolute_difference(self):
        rows = [list(row) for row in self.rows]
        # Perturb the value at each row's reference greedy index: one negative, one positive.
        first = max(range(self.n_vocab), key=lambda i: self.rows[0][i])
        second = max(range(self.n_vocab), key=lambda i: self.rows[1][i])
        rows[0][first] = self.rows[0][first] - 0.5
        rows[1][second] = self.rows[1][second] + 0.01
        result = run(self.reference, self.candidate(rows=rows), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("max_top1_abs_diff=0.5", result.stdout)

    def test_zero_norm_receipt_is_strict_json_with_allow_nan_false(self):
        rows = [list(row) for row in self.rows]
        rows[0] = [0.0] * self.n_vocab
        reference = write(self.root / "zero-ref.f32le", rows, self.n_vocab)
        out = self.root / "strict.json"
        result = run(reference, self.candidate(), "--n-vocab", self.n_vocab, "--json", out)
        self.assertEqual(result.returncode, 3, result.stderr)
        text = out.read_text()
        json.loads(text, parse_constant=lambda value: self.fail(f"non-strict JSON constant {value}"))
        receipt = json.loads(text)
        self.assertEqual(receipt["summary"]["verdicts"], ["zero_norm_reference"])
        self.assertEqual(receipt["summary"]["invalid_rows"], 1)
        self.assertIsNone(receipt["rows"][0].get("cosine"))
        self.assertFalse(receipt["rows"][0]["row_pass"])

    def test_missing_file_is_usage_error(self):
        result = run(self.root / "absent.f32le", self.candidate(), "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 2, result.stderr)


if __name__ == "__main__":
    unittest.main()
