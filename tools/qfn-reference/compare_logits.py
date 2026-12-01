#!/usr/bin/env python3
"""Compare two full-vocabulary logit dumps and emit the G1 receipt.

Layout: little-endian float32, ``n_vocab`` values per position, positions in token order.
The reference runner writes every position; the candidate's ``--all-logits`` must produce the
same layout (its ``--logits`` stays final-position-only and is not comparable position by position).

Thresholds are the predeclared ones from ``docs/cpu-reference.md`` / ``TOLERANCE.md``. This tool
never decides that "close enough" means parity for a different model, quantization, KV type or
token list: the caller names both artifacts and their digests in the receipt.

``--protocol v1`` (default) is unchanged and byte-identical, so recorded v1 receipts replay.
``--protocol v2`` is the "G1 protocol v2" of ``docs/cpu-reference.md``: ``KL(reference ||
candidate)`` over the full-vocabulary softmax (per position and mean) and the log-probability gap
at the reference greedy token, with greedy equality only where the reference margin is not fragile.
v1's raw metrics stay in the receipt as diagnostics, not as gates. v2's thresholds are the
predeclared constants and accept no override.

Exit codes:
  0  pass
  1  a gate failed
  2  usage or unreadable input
  3  invalid comparison (layout, position count, non-finite value, zero-norm row)
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import sys

DEFAULT_EXPECT_POSITIONS = 12
DEFAULT_THRESHOLDS = {
    "cos_min": 0.9999,
    "rel_l2_max": 1e-3,
    "top1_abs_max": 0.02,
    "margin_floor": 0.01,
}
# ``docs/cpu-reference.md`` "G1 protocol v2": the distribution is gated, the raw vectors are not.
DEFAULT_THRESHOLDS_V2 = {
    "kl_mean_max": 1e-3,
    "kl_max": 1e-2,
    "logprob_abs_max": 0.05,
    "margin_floor": 0.1,
}
MAX_VOCAB = 1 << 24


class InputError(Exception):
    """Unreadable or unusable argument or file."""


class InvalidComparison(Exception):
    """The artifacts cannot be scored under this protocol."""


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_int(text: str) -> int:
    try:
        value = int(text, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a base-10 integer") from error
    if value < 2:
        raise argparse.ArgumentTypeError("must be at least 2 (a logit vector needs two entries)")
    if value > MAX_VOCAB:
        raise argparse.ArgumentTypeError(f"must be at most {MAX_VOCAB}")
    return value


def load_rows(path: str, n_vocab: int) -> tuple[list[array.array], str]:
    """Reads whole rows; a partial trailing row is a malformed artifact, not a tolerance case."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        raise InputError(f"cannot read {path}: {error}") from error
    row_bytes = n_vocab * 4
    if not data:
        raise InvalidComparison(f"{path} is empty")
    if len(data) % row_bytes != 0:
        raise InvalidComparison(
            f"{path}: {len(data)} bytes is not a whole number of rows "
            f"({n_vocab} f32 values = {row_bytes} bytes per position)"
        )
    floats = array.array("f")
    floats.frombytes(data)
    if sys.byteorder != "little":
        floats.byteswap()
    rows = [floats[i * n_vocab:(i + 1) * n_vocab] for i in range(len(floats) // n_vocab)]
    return rows, hashlib.sha256(data).hexdigest()


def greedy(row: array.array) -> tuple[int, float]:
    """Lowest index among equal maxima, matching the runner's documented rule."""
    best, best_value = -1, -math.inf
    for index, value in enumerate(row):
        if value > best_value:
            best, best_value = index, value
    return best, best_value


def top2_margin(row: array.array) -> float:
    first, second = -math.inf, -math.inf
    for value in row:
        if value > first:
            first, second = value, first
        elif value > second:
            second = value
    return first - second


def row_metrics(reference: array.array, candidate: array.array) -> dict:
    """One position's metrics, or a verdict when the row cannot be scored."""
    for name, row in (("reference", reference), ("candidate", candidate)):
        if not all(math.isfinite(value) for value in row):
            return {"verdict": f"non_finite_{name}", "metrics": None}
    norm_reference = math.sqrt(sum(float(value) * float(value) for value in reference))
    norm_candidate = math.sqrt(sum(float(value) * float(value) for value in candidate))
    if norm_reference == 0.0:
        return {"verdict": "zero_norm_reference", "metrics": None}
    if norm_candidate == 0.0:
        return {"verdict": "zero_norm_candidate", "metrics": None}

    greedy_reference, max_reference = greedy(reference)
    greedy_candidate, _ = greedy(candidate)
    margin = top2_margin(reference)

    dot = 0.0
    squared_reference = 0.0
    squared_candidate = 0.0
    squared_difference = 0.0
    max_abs_difference = 0.0
    max_abs_index = -1
    for index in range(len(reference)):
        a = float(reference[index])
        b = float(candidate[index])
        dot += a * b
        squared_reference += a * a
        squared_candidate += b * b
        difference = b - a
        squared_difference += difference * difference
        if abs(difference) > max_abs_difference:
            max_abs_difference = abs(difference)
            max_abs_index = index

    cosine = dot / math.sqrt(squared_reference * squared_candidate)
    relative_l2 = math.sqrt(squared_difference) / math.sqrt(squared_reference)
    top1_diff = float(candidate[greedy_reference]) - float(reference[greedy_reference])

    return {
        "verdict": None,
        "metrics": {
            "greedy_ref": greedy_reference,
            "greedy_cand": greedy_candidate,
            "greedy_agree": greedy_candidate == greedy_reference,
            "margin_ref": margin,
            "max_ref": max_reference,
            "cosine": cosine,
            "relative_l2": relative_l2,
            "max_abs_diff": max_abs_difference,
            "max_abs_index": max_abs_index,
            "top1_diff": top1_diff,
            "top1_abs_diff": abs(top1_diff),
        },
    }


def log_softmax(row: array.array) -> list[float]:
    """Shifted log-softmax: subtract the row maximum before the normalizer, not after.

    ``x - (max + log sum)`` cancels the whole normalizer when ``|max|`` is far larger than the
    row's spread (two uniform rows of ``1e20`` would lose ``log 2``), so the maximum is removed
    first and the sum stays a small number.
    """
    peak = max(row)
    log_sum = math.log(math.fsum(math.exp(float(value) - peak) for value in row))
    return [(float(value) - peak) - log_sum for value in row]


def distribution_metrics(reference: array.array, candidate: array.array, greedy_reference: int) -> dict:
    """``KL(reference || candidate)`` over the full-vocabulary softmax, and the log-probability gap
    at the reference greedy token.

    Only scorable rows reach this function, so both rows are finite and every log-probability is
    finite. Individual probabilities may still underflow to 0 for a logit far below the row
    maximum; that is their limit and contributes 0 to the sum, so no term can be ``inf`` or ``nan``.
    """
    logp_reference_row = log_softmax(reference)
    logp_candidate_row = log_softmax(candidate)
    kl = math.fsum(
        math.exp(logp_reference) * (logp_reference - logp_candidate)
        for logp_reference, logp_candidate in zip(logp_reference_row, logp_candidate_row)
    )
    logp_reference = logp_reference_row[greedy_reference]
    logp_candidate = logp_candidate_row[greedy_reference]
    delta = logp_candidate - logp_reference
    return {
        "kl": max(kl, 0.0),  # KL is non-negative; a sum below 0 is noise on near-identical rows
        "logp_ref_greedy": logp_reference,
        "logp_cand_greedy": logp_candidate,
        "logp_delta": delta,
        "logp_abs_delta": abs(delta),
    }


def distribution_checks(metrics: dict, fragile: bool, thresholds: dict) -> dict:
    """v2 gates for one position: KL here, the log-probability gap, non-fragile greedy."""
    return {
        "greedy": metrics["greedy_agree"] if not fragile else True,
        "kl": metrics["kl"] <= thresholds["kl_max"],
        "logprob": metrics["logp_abs_delta"] <= thresholds["logprob_abs_max"],
    }


def compare(reference_path: str, candidate_path: str, n_vocab: int, expect_positions: int,
            thresholds: dict, protocol: str = "v1") -> dict:
    reference_rows, reference_sha = load_rows(reference_path, n_vocab)
    candidate_rows, candidate_sha = load_rows(candidate_path, n_vocab)

    if len(reference_rows) != expect_positions:
        raise InvalidComparison(
            f"reference has {len(reference_rows)} positions, protocol expects {expect_positions}"
        )
    if len(candidate_rows) != expect_positions:
        raise InvalidComparison(
            f"candidate has {len(candidate_rows)} positions, protocol expects {expect_positions}"
        )

    check_names = ("greedy", "kl", "logprob") if protocol == "v2" else (
        "greedy", "cosine", "relative_l2", "top1_abs")
    rows = []
    invalid_rows = 0
    for position in range(expect_positions):
        scored = row_metrics(reference_rows[position], candidate_rows[position])
        if scored["verdict"] is not None:
            invalid_rows += 1
            rows.append({
                "position": position,
                "verdict": scored["verdict"],
                "pass": dict.fromkeys(check_names, False),
                "row_pass": False,
            })
            continue

        metrics = scored["metrics"]
        if protocol == "v2":
            metrics.update(distribution_metrics(
                reference_rows[position], candidate_rows[position], metrics["greedy_ref"]))
        fragile = metrics["margin_ref"] < thresholds["margin_floor"]
        checks = distribution_checks(metrics, fragile, thresholds) if protocol == "v2" else {
            "greedy": metrics["greedy_agree"] if not fragile else True,
            "cosine": metrics["cosine"] >= thresholds["cos_min"],
            "relative_l2": metrics["relative_l2"] <= thresholds["rel_l2_max"],
            "top1_abs": metrics["top1_abs_diff"] <= thresholds["top1_abs_max"],
        }
        row = {
            "position": position,
            "verdict": None,
            "greedy_ref": metrics["greedy_ref"],
            "greedy_cand": metrics["greedy_cand"],
            "greedy_agree": metrics["greedy_agree"],
            "greedy_checked": not fragile,
            "margin_ref": metrics["margin_ref"],
            "tie_fragile": fragile,
            "max_ref": metrics["max_ref"],
            "cosine": metrics["cosine"],
            "relative_l2": metrics["relative_l2"],
            "max_abs_diff": metrics["max_abs_diff"],
            "max_abs_index": metrics["max_abs_index"],
            "top1_diff": metrics["top1_diff"],
            "top1_abs_diff": metrics["top1_abs_diff"],
            "pass": checks,
            "row_pass": all(checks.values()),
        }
        if protocol == "v2":
            row.update(metrics)  # appends the distribution metrics after the shared row fields
        rows.append(row)

    scored_rows = [row for row in rows if row["verdict"] is None]
    summary = {
        "positions": expect_positions,
        "expected_positions": expect_positions,
        "n_vocab": n_vocab,
        "invalid_rows": invalid_rows,
        "verdicts": sorted({row["verdict"] for row in rows if row["verdict"]}),
        "greedy_agree_all_non_fragile": all(row["pass"]["greedy"] for row in scored_rows) if scored_rows else False,
        "tie_fragile_positions": [row["position"] for row in scored_rows if row["tie_fragile"]],
        "min_cosine": min((row["cosine"] for row in scored_rows), default=None),
        "max_relative_l2": max((row["relative_l2"] for row in scored_rows), default=None),
        "max_abs_diff": max((row["max_abs_diff"] for row in scored_rows), default=None),
        "max_top1_abs_diff": max((row["top1_abs_diff"] for row in scored_rows), default=None),
        "rows_passing": sum(1 for row in rows if row["row_pass"]),
    }
    if protocol == "v2":
        mean_kl = math.fsum(row["kl"] for row in scored_rows) / len(scored_rows) if scored_rows else None
        summary.update({
            "mean_kl": mean_kl,
            "max_kl": max((row["kl"] for row in scored_rows), default=None),
            "max_logp_abs_delta": max((row["logp_abs_delta"] for row in scored_rows), default=None),
            "kl_mean_pass": mean_kl is not None and mean_kl <= thresholds["kl_mean_max"],
            "greedy_mismatches": [row["position"] for row in scored_rows if not row["greedy_agree"]],
        })
    summary["pass"] = (
        invalid_rows == 0
        and summary["rows_passing"] == expect_positions
        and summary["greedy_agree_all_non_fragile"]
        and summary.get("kl_mean_pass", True)
    )
    receipt = {
        "tool": "daflash-compare-logits/1" if protocol == "v1" else "daflash-compare-logits/2",
        "layout": "f32le, n_vocab per position, token order",
        "protocol": {
            "expect_positions": expect_positions,
            "thresholds": thresholds,
        },
        "reference": {"path": reference_path, "sha256": reference_sha},
        "candidate": {"path": candidate_path, "sha256": candidate_sha},
        "summary": summary,
        "rows": rows,
    }
    if protocol == "v2":
        receipt["protocol"]["name"] = protocol
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--n-vocab", type=positive_int, required=True)
    parser.add_argument("--expect-positions", type=int, default=DEFAULT_EXPECT_POSITIONS)
    parser.add_argument("--json", dest="json_path")
    parser.add_argument("--protocol", choices=("v1", "v2"), default="v1",
                        help="v1: raw-logit gates (default, unchanged); v2: distribution gates")
    parser.add_argument("--cos-min", type=float, default=DEFAULT_THRESHOLDS["cos_min"])
    parser.add_argument("--rel-l2-max", type=float, default=DEFAULT_THRESHOLDS["rel_l2_max"])
    parser.add_argument("--top1-abs-max", type=float, default=DEFAULT_THRESHOLDS["top1_abs_max"])
    parser.add_argument("--margin-floor", type=float, default=None,
                        help="v1 only: reference top-1 margin below which greedy is not checked "
                             "(default 0.01; v2 fixes it at 0.1 and takes no override)")
    args = parser.parse_args(argv)

    if args.expect_positions < 1:
        parser.error("--expect-positions must be at least 1")
    if args.protocol == "v2":
        # v2 thresholds are predeclared by the protocol owner, so nothing here may move them.
        if args.margin_floor is not None:
            parser.error("--margin-floor is fixed at 0.1 for v2; v2 takes no threshold override")
        legacy = {key: getattr(args, key) for key in ("cos_min", "rel_l2_max", "top1_abs_max")}
        if legacy != {key: DEFAULT_THRESHOLDS[key] for key in legacy}:
            parser.error("--cos-min, --rel-l2-max and --top1-abs-max are v1 gates; "
                         "v2 reports those raw metrics as diagnostics only")
        thresholds = dict(DEFAULT_THRESHOLDS_V2)
    else:
        thresholds = {
            "cos_min": args.cos_min,
            "rel_l2_max": args.rel_l2_max,
            "top1_abs_max": args.top1_abs_max,
            "margin_floor": DEFAULT_THRESHOLDS["margin_floor"] if args.margin_floor is None else args.margin_floor,
        }
        if not 0.0 < thresholds["cos_min"] <= 1.0:
            parser.error("--cos-min must be in (0, 1]")
        if not 0.0 < thresholds["rel_l2_max"]:
            parser.error("--rel-l2-max must be positive")
        if thresholds["top1_abs_max"] < 0.0 or thresholds["margin_floor"] < 0.0:
            parser.error("--top1-abs-max and --margin-floor must be non-negative")

    try:
        receipt = compare(args.reference, args.candidate, args.n_vocab, args.expect_positions,
                          thresholds, args.protocol)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except InvalidComparison as error:
        print(f"error: {error}", file=sys.stderr)
        return 3

    summary = receipt["summary"]
    print(
        f"positions={summary['positions']} n_vocab={summary['n_vocab']} "
        f"invalid_rows={summary['invalid_rows']} verdicts={summary['verdicts']}"
    )
    print(
        f"greedy_agree_all_non_fragile={summary['greedy_agree_all_non_fragile']} "
        f"tie_fragile={summary['tie_fragile_positions']}"
    )
    print(
        f"min_cosine={summary['min_cosine']} max_relative_l2={summary['max_relative_l2']} "
        f"max_abs_diff={summary['max_abs_diff']} max_top1_abs_diff={summary['max_top1_abs_diff']}"
    )
    if args.protocol == "v2":
        print(
            f"mean_kl={summary['mean_kl']} max_kl={summary['max_kl']} "
            f"max_logp_abs_delta={summary['max_logp_abs_delta']} "
            f"kl_mean_pass={summary['kl_mean_pass']} greedy_mismatches={summary['greedy_mismatches']}"
        )
    for row in receipt["rows"]:
        if row["verdict"] is not None:
            print(f"  pos {row['position']}: verdict={row['verdict']} pass=False")
            continue
        distribution = ("" if args.protocol == "v1" else
                        f" kl={row['kl']:.6g} logp_abs={row['logp_abs_delta']:.6g}")
        print(
            f"  pos {row['position']}: greedy ref={row['greedy_ref']} cand={row['greedy_cand']} "
            f"checked={row['greedy_checked']} margin={row['margin_ref']:.6g} "
            f"cos={row['cosine']:.12g} rel_l2={row['relative_l2']:.6g} "
            f"top1_abs={row['top1_abs_diff']:.6g}{distribution} pass={row['row_pass']}"
        )
    print(f"pass={summary['pass']}")

    if args.json_path:
        try:
            with open(args.json_path, "w", encoding="utf-8") as handle:
                json.dump(receipt, handle, indent=2, allow_nan=False)
                handle.write("\n")
        except OSError as error:
            print(f"error: cannot write {args.json_path}: {error}", file=sys.stderr)
            return 2
        print(f"receipt={args.json_path}")

    if summary["invalid_rows"] > 0:
        return 3
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
