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


# Frozen stdout of the pre-v2 comparator (sha256 86ff2fe5…) on the fixture below. v1 stays the
# default and must keep replaying recorded receipts byte-for-byte, so this is a regression lock,
# not a description of new behaviour.
V1_FROZEN_STDOUT = [
    "positions=12 n_vocab=8 invalid_rows=0 verdicts=[]",
    "greedy_agree_all_non_fragile=False tie_fragile=[6]",
    "min_cosine=0.3770014720748003 max_relative_l2=2.4567878330100403 "
    "max_abs_diff=1.3000099658966064 max_top1_abs_diff=9.98377799987793e-06",
    "  pos 0: greedy ref=6 cand=6 checked=True margin=0.1 cos=0.999999998952 rel_l2=4.65024e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 1: greedy ref=5 cand=5 checked=True margin=0.1 cos=0.99999999877 rel_l2=4.99942e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 2: greedy ref=4 cand=4 checked=True margin=0.1 cos=0.999999998627 rel_l2=5.25165e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 3: greedy ref=3 cand=0 checked=True margin=0.1 cos=0.377001472075 rel_l2=2.45679 "
    "top1_abs=9.98378e-06 pass=False",
    "  pos 4: greedy ref=2 cand=2 checked=True margin=0.1 cos=0.999999998627 rel_l2=5.25165e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 5: greedy ref=1 cand=1 checked=True margin=0.1 cos=0.99999999877 rel_l2=4.99942e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 6: greedy ref=0 cand=0 checked=False margin=0 cos=0.999999998952 rel_l2=4.6485e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 7: greedy ref=6 cand=6 checked=True margin=0.1 cos=0.999999998952 rel_l2=4.65024e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 8: greedy ref=5 cand=5 checked=True margin=0.1 cos=0.99999999877 rel_l2=4.99942e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 9: greedy ref=4 cand=4 checked=True margin=0.1 cos=0.999999998627 rel_l2=5.25165e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 10: greedy ref=3 cand=3 checked=True margin=0.1 cos=0.999999998572 rel_l2=5.3447e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "  pos 11: greedy ref=2 cand=2 checked=True margin=0.1 cos=0.999999998627 rel_l2=5.25165e-05 "
    "top1_abs=9.98378e-06 pass=True",
    "pass=False",
]


def softmax(logits: list[float]) -> list[float]:
    weights = [math.exp(value) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def kl_divergence(reference: list[float], candidate: list[float]) -> float:
    """KL(reference || candidate) written out over the softmax, independent of the tool's form."""
    p, q = softmax(reference), softmax(candidate)
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))


class ProtocolV1CompatibilityTests(unittest.TestCase):
    """v1 is the default and its output must not move."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.dir.name)
        self.n_vocab = 8
        self.reference = write(self.root / "ref.f32le", base_rows(self.n_vocab), self.n_vocab)
        rows = [[value + 1e-5 for value in row] for row in base_rows(self.n_vocab)]
        rows[3][0] = max(rows[3]) + 1.0
        self.candidate = write(self.root / "cand.f32le", rows, self.n_vocab)

    def tearDown(self):
        self.dir.cleanup()

    def test_default_protocol_is_v1_and_stdout_is_frozen(self):
        result = run(self.reference, self.candidate, "--n-vocab", self.n_vocab)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout.splitlines(), V1_FROZEN_STDOUT)
        explicit = run(self.reference, self.candidate, "--n-vocab", self.n_vocab, "--protocol", "v1")
        self.assertEqual(explicit.stdout, result.stdout)

    def test_v1_receipt_keeps_its_identity_and_gate_names(self):
        out = self.root / "v1.json"
        result = run(self.reference, self.candidate, "--n-vocab", self.n_vocab, "--json", out)
        self.assertEqual(result.returncode, 1, result.stderr)
        receipt = json.loads(out.read_text())
        self.assertEqual(receipt["tool"], "daflash-compare-logits/1")
        self.assertEqual(receipt["protocol"], {
            "expect_positions": 12,
            "thresholds": {"cos_min": 0.9999, "rel_l2_max": 1e-3,
                           "top1_abs_max": 0.02, "margin_floor": 0.01},
        })
        self.assertEqual(set(receipt["rows"][0]["pass"]), {"greedy", "cosine", "relative_l2", "top1_abs"})
        self.assertNotIn("kl", receipt["rows"][0])
        self.assertNotIn("mean_kl", receipt["summary"])


    def test_v1_receipt_shape_matches_the_recorded_g1_receipt(self):
        # The November raw dumps are outside Git, but their receipt is not: it pins the v1 schema
        # that a replay must still produce. The dumps themselves are not recollectable.
        recorded_path = pathlib.Path(__file__).resolve().parents[3] / "docs/evidence/g1-20261129/g1-compare.json"
        if not recorded_path.exists():
            self.skipTest(f"recorded receipt not present: {recorded_path}")
        recorded = json.loads(recorded_path.read_text())
        out = self.root / "v1.json"
        result = run(self.reference, self.candidate, "--n-vocab", self.n_vocab, "--json", out)
        self.assertEqual(result.returncode, 1, result.stderr)
        fresh = json.loads(out.read_text())
        self.assertEqual(list(fresh), list(recorded))
        self.assertEqual(fresh["tool"], recorded["tool"])
        self.assertEqual(fresh["layout"], recorded["layout"])
        self.assertEqual(fresh["protocol"], recorded["protocol"])
        self.assertEqual(list(fresh["summary"]), list(recorded["summary"]))
        self.assertEqual(list(fresh["rows"][0]), list(recorded["rows"][0]))
        self.assertEqual(list(fresh["rows"][0]["pass"]), list(recorded["rows"][0]["pass"]))


class ProtocolV2Tests(unittest.TestCase):
    """G1 protocol v2: full-vocabulary KL, the log-probability gap, and non-fragile greedy."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def pair(self, reference_rows, candidate_rows, n_vocab, name="pair"):
        return (
            write(self.root / f"{name}-ref.f32le", reference_rows, n_vocab),
            write(self.root / f"{name}-cand.f32le", candidate_rows, n_vocab),
        )

    def v2(self, reference, candidate, n_vocab, *extra):
        out = self.root / "v2.json"
        result = run(reference, candidate, "--n-vocab", n_vocab, "--protocol", "v2", "--json", out, *extra)
        return result, json.loads(out.read_text())

    def test_identical_artifacts_pass_with_zero_kl(self):
        n_vocab = 8
        rows = base_rows(n_vocab)
        reference, candidate = self.pair(rows, rows, n_vocab)
        result, receipt = self.v2(reference, candidate, n_vocab)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(receipt["tool"], "daflash-compare-logits/2")
        self.assertEqual(receipt["protocol"]["name"], "v2")
        self.assertEqual(receipt["summary"]["mean_kl"], 0.0)
        self.assertEqual(receipt["summary"]["max_kl"], 0.0)
        self.assertTrue(receipt["summary"]["pass"])

    def test_offset_candidate_is_invariant_where_v1_rejects_it(self):
        # A constant shift leaves the distribution, both greedy IDs and the margin alone but moves
        # cosine, relative L2 and |dlogit|: the v1 bounds reject these artifacts, the v2 bounds do not.
        n_vocab = 8
        reference_rows = base_rows(n_vocab)
        shifted = [[value + 0.5 for value in row] for row in reference_rows]
        reference, candidate = self.pair(reference_rows, shifted, n_vocab)
        v1 = run(reference, candidate, "--n-vocab", n_vocab)
        self.assertEqual(v1.returncode, 1, v1.stderr)
        self.assertIn("cos=0.251383423807", v1.stdout)
        result, receipt = self.v2(reference, candidate, n_vocab)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(receipt["summary"]["max_kl"], 1e-9)
        self.assertLess(receipt["summary"]["max_logp_abs_delta"], 1e-6)
        # The same shift on the reference side is equally invisible to the distribution gates.
        reference2, candidate2 = self.pair(shifted, reference_rows, n_vocab, name="rev")
        result2, receipt2 = self.v2(reference2, candidate2, n_vocab)
        self.assertEqual(result2.returncode, 0, result2.stderr)
        self.assertLess(receipt2["summary"]["max_kl"], 1e-9)

    def test_directional_kl_matches_a_hand_computed_two_token_case(self):
        # Reference uniform, candidate softmax(ln 3, 0) = (3/4, 1/4).
        # KL(ref||cand) = 0.5 ln(2/3) + 0.5 ln 2 = 0.1438410362 nats.
        # KL(cand||ref) = 0.75 ln 1.5 + 0.25 ln 0.5 = 0.1308120359 nats: the direction matters.
        reference_logits, candidate_logits = [1.0, 1.0], [1.0 + math.log(3.0), 1.0]
        expected = kl_divergence(reference_logits, candidate_logits)
        reverse = kl_divergence(candidate_logits, reference_logits)
        self.assertNotAlmostEqual(expected, reverse, places=3)
        reference, candidate = self.pair([reference_logits], [candidate_logits], 2, name="fwd")
        result, receipt = self.v2(reference, candidate, 2, "--expect-positions", 1)
        self.assertEqual(result.returncode, 1, result.stderr)
        row = receipt["rows"][0]
        self.assertAlmostEqual(row["kl"], expected, places=7)
        self.assertAlmostEqual(row["logp_delta"], math.log(1.5), places=7)
        self.assertEqual(row["pass"], {"greedy": True, "kl": False, "logprob": False})
        back, back_receipt = self.pair([candidate_logits], [reference_logits], 2, name="rev")
        _, reversed_receipt = self.v2(back, back_receipt, 2, "--expect-positions", 1)
        self.assertAlmostEqual(reversed_receipt["rows"][0]["kl"], reverse, places=7)

    def test_small_hand_computed_kl_passes_both_gates(self):
        # softmax(1.01, 1.0) is 0.25% away from uniform: KL ~ 2e-5 nats, |delta log p| ~ 0.005.
        reference_logits, candidate_logits = [1.0, 1.0], [1.01, 1.0]
        reference, candidate = self.pair([reference_logits], [candidate_logits], 2)
        result, receipt = self.v2(reference, candidate, 2, "--expect-positions", 1)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = receipt["rows"][0]
        self.assertAlmostEqual(row["kl"], kl_divergence(reference_logits, candidate_logits), places=7)
        self.assertAlmostEqual(row["logp_abs_delta"], 0.005, places=3)
        self.assertTrue(row["row_pass"])

    def test_kl_gate_fails_alone_when_tail_mass_moves(self):
        # The reference greedy token keeps its probability, so only the KL gate trips.
        reference, candidate = self.pair([[5.0, 0.0, 0.0, 0.0]], [[5.0, -5.0, -5.0, -5.0]], 4)
        result, receipt = self.v2(reference, candidate, 4, "--expect-positions", 1)
        self.assertEqual(result.returncode, 1, result.stderr)
        row = receipt["rows"][0]
        self.assertFalse(row["pass"]["kl"])
        self.assertTrue(row["pass"]["logprob"])
        self.assertTrue(row["pass"]["greedy"])
        self.assertGreater(row["kl"], 1e-2)
        self.assertLess(row["logp_abs_delta"], 0.05)

    def test_logprob_gate_fails_alone_on_a_peaked_row(self):
        # softmax(ln 4, 0) = (0.8, 0.2); candidate softmax(ln(0.76/0.24), 0) = (0.76, 0.24).
        # KL = 0.8 ln(0.8/0.76) + 0.2 ln(0.2/0.24) = 0.00457, inside the bound, while the greedy
        # token loses ln(0.76/0.8) = 0.0513 nats, outside it. Both gates are needed.
        reference_logits = [math.log(4.0), 0.0]
        candidate_logits = [math.log(0.76 / 0.24), 0.0]
        reference, candidate = self.pair([reference_logits], [candidate_logits], 2)
        result, receipt = self.v2(reference, candidate, 2, "--expect-positions", 1)
        self.assertEqual(result.returncode, 1, result.stderr)
        row = receipt["rows"][0]
        expected_kl = 0.8 * math.log(0.8 / 0.76) + 0.2 * math.log(0.2 / 0.24)
        self.assertAlmostEqual(row["kl"], expected_kl, places=7)
        self.assertAlmostEqual(row["logp_delta"], math.log(0.76 / 0.8), places=7)
        self.assertLess(row["kl"], 1e-2)
        self.assertGreater(row["logp_abs_delta"], 0.05)
        self.assertTrue(row["greedy_checked"])
        self.assertEqual(row["pass"], {"greedy": True, "kl": True, "logprob": False})

    def test_large_common_offset_does_not_swallow_the_normalizer(self):
        # Two uniform rows are the same distribution whatever the offset. Subtracting the row
        # maximum after adding the normalizer would lose log 2 here and turn this into a failure.
        reference, candidate = self.pair([[1e20, 1e20]], [[1.0, 1.0]], 2)
        result, receipt = self.v2(reference, candidate, 2, "--expect-positions", 1)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = receipt["rows"][0]
        self.assertAlmostEqual(row["logp_ref_greedy"], -math.log(2.0), places=6)
        self.assertEqual(row["kl"], 0.0)
        self.assertEqual(row["logp_delta"], 0.0)
        self.assertEqual(receipt["summary"]["mean_kl"], 0.0)

    def test_greedy_is_not_checked_below_the_v2_margin(self):
        # Reference margin 0.04: fragile for v2 (0.1), checked by v1 (0.01). The candidate swaps
        # the top two tokens, which costs exactly the 0.04 logit gap at the reference greedy token.
        reference_row = [0.0] * 8
        reference_row[0], reference_row[1] = 1.0, 0.96
        candidate_row = [0.0] * 8
        candidate_row[0], candidate_row[1] = 0.96, 1.0
        reference, candidate = self.pair([reference_row], [candidate_row], 8)
        v1 = run(reference, candidate, "--n-vocab", 8, "--expect-positions", 1)
        self.assertEqual(v1.returncode, 1, v1.stderr)
        self.assertIn("greedy_agree_all_non_fragile=False", v1.stdout)
        result, receipt = self.v2(reference, candidate, 8, "--expect-positions", 1)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = receipt["rows"][0]
        self.assertTrue(row["tie_fragile"])
        self.assertFalse(row["greedy_checked"])
        self.assertFalse(row["greedy_agree"])
        self.assertEqual(receipt["summary"]["greedy_mismatches"], [0])
        self.assertTrue(receipt["summary"]["greedy_agree_all_non_fragile"])

    def test_mean_kl_gate_is_separate_from_the_per_position_gate(self):
        # softmax(2,0,0) vs softmax(2,0.2,0.2): KL 0.00348 per row, inside the per-position bound,
        # and |delta log p| 0.0461, inside the log-probability bound. Twelve such rows push the
        # mean to 0.00348, above 1e-3: every row passes and the comparison still fails.
        reference_row, candidate_row = [2.0, 0.0, 0.0], [2.0, 0.2, 0.2]
        reference, candidate = self.pair([reference_row] * 12, [candidate_row] * 12, 3)
        result, receipt = self.v2(reference, candidate, 3)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue(all(row["row_pass"] for row in receipt["rows"]))
        self.assertAlmostEqual(receipt["summary"]["mean_kl"],
                               kl_divergence(reference_row, candidate_row), places=7)
        self.assertLessEqual(receipt["summary"]["max_kl"], 1e-2)
        self.assertGreater(receipt["summary"]["mean_kl"], 1e-3)
        self.assertFalse(receipt["summary"]["kl_mean_pass"])
        self.assertFalse(receipt["summary"]["pass"])

    def test_underflowed_probability_stays_finite_and_strict(self):
        # 0 vs -1000 logits: exp underflows to 0 for the candidate's tail, so a probability-based
        # KL would divide by zero. The log-probability form keeps the result finite and JSON-strict.
        reference, candidate = self.pair([[1.0, 1.0, 1.0, 1.0]], [[1.0, -1000.0, -1000.0, -1000.0]], 4)
        result, receipt = self.v2(reference, candidate, 4, "--expect-positions", 1)
        self.assertEqual(result.returncode, 1, result.stderr)
        row = receipt["rows"][0]
        self.assertTrue(math.isfinite(row["kl"]))
        self.assertGreater(row["kl"], 100.0)
        self.assertFalse(row["pass"]["kl"])
        json.loads((self.root / "v2.json").read_text(),
                   parse_constant=lambda value: self.fail(f"non-strict JSON constant {value}"))

    def test_invalid_rows_keep_their_verdict_and_v2_gate_names(self):
        rows = base_rows(8)
        rows[0][0] = math.inf
        zero = base_rows(8)
        zero[5] = [0.0] * 8
        reference = write(self.root / "zero-ref.f32le", zero, 8)
        candidate = write(self.root / "bad-cand.f32le", rows, 8)
        result, receipt = self.v2(reference, candidate, 8)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertEqual(receipt["rows"][0]["verdict"], "non_finite_candidate")
        self.assertEqual(receipt["rows"][5]["verdict"], "zero_norm_reference")
        self.assertEqual(receipt["rows"][0]["pass"], {"greedy": False, "kl": False, "logprob": False})
        self.assertIsNone(receipt["rows"][0].get("kl"))
        self.assertEqual(receipt["summary"]["invalid_rows"], 2)
        self.assertFalse(receipt["summary"]["pass"])
        # The mean covers the ten scorable rows only; the verdict comes from the invalid ones.
        self.assertEqual(receipt["summary"]["mean_kl"], 0.0)
        self.assertTrue(receipt["summary"]["kl_mean_pass"])

    def test_shape_gates_are_shared_with_v1(self):
        n_vocab = 8
        rows = base_rows(n_vocab)
        reference = write(self.root / "ref.f32le", rows, n_vocab)
        short = self.root / "short.f32le"
        short.write_bytes(reference.read_bytes()[:-3])
        result = run(reference, short, "--n-vocab", n_vocab, "--protocol", "v2")
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("not a whole number of rows", result.stderr)
        eleven = write(self.root / "eleven.f32le", rows[:-1], n_vocab)
        result = run(reference, eleven, "--n-vocab", n_vocab, "--protocol", "v2")
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("protocol expects 12", result.stderr)

    def test_v1_gate_flags_are_rejected_under_v2(self):
        reference, candidate = self.pair(base_rows(8), base_rows(8), 8)
        for flag, value in (("--cos-min", "0.5"), ("--rel-l2-max", "0.5"), ("--top1-abs-max", "0.5")):
            result = run(reference, candidate, "--n-vocab", 8, "--protocol", "v2", flag, value)
            self.assertEqual(result.returncode, 2, (flag, result.stderr))
            self.assertIn("v1 gates", result.stderr)

    def test_v2_thresholds_are_frozen_and_take_no_override(self):
        # A caller must not be able to loosen a qualification bound, and a non-finite value must
        # never reach the receipt (inf would bypass a gate, nan would break strict JSON).
        reference, candidate = self.pair(base_rows(8), base_rows(8), 8)
        for flag, value in (("--kl-mean-max", "0.5"), ("--kl-max", "0.5"), ("--logprob-abs-max", "0.5")):
            result = run(reference, candidate, "--n-vocab", 8, "--protocol", "v2", flag, value)
            self.assertEqual(result.returncode, 2, (flag, result.stderr))
            self.assertIn("unrecognized arguments", result.stderr)
        for value in ("0.1", "0.05", "inf", "nan", "0"):
            result = run(reference, candidate, "--n-vocab", 8, "--protocol", "v2", "--margin-floor", value)
            self.assertEqual(result.returncode, 2, (value, result.stderr))
            self.assertIn("no threshold override", result.stderr)
        out = self.root / "v2.json"
        result = run(reference, candidate, "--n-vocab", 8, "--protocol", "v2", "--json", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(out.read_text())["protocol"]["thresholds"], {
            "kl_mean_max": 1e-3, "kl_max": 1e-2, "logprob_abs_max": 0.05, "margin_floor": 0.1})

    def test_margin_floor_default_depends_on_the_protocol(self):
        reference, candidate = self.pair(base_rows(8), base_rows(8), 8)
        out = self.root / "v1.json"
        v1 = run(reference, candidate, "--n-vocab", 8, "--json", out)
        self.assertEqual(v1.returncode, 0, v1.stderr)
        self.assertEqual(json.loads(out.read_text())["protocol"]["thresholds"]["margin_floor"], 0.01)
        # v1 keeps its override; v2 does not take one.
        v1_override = run(reference, candidate, "--n-vocab", 8, "--json", out, "--margin-floor", 0.02)
        self.assertEqual(v1_override.returncode, 0, v1_override.stderr)
        self.assertEqual(json.loads(out.read_text())["protocol"]["thresholds"]["margin_floor"], 0.02)
        _, v2 = self.v2(reference, candidate, 8)
        self.assertEqual(v2["protocol"]["thresholds"]["margin_floor"], 0.1)


if __name__ == "__main__":
    unittest.main()
