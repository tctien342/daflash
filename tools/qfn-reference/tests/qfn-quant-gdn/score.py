"""Score full ordinary logits and the within-engine conversion contrasts."""

import math
import struct

from f32_protocol import ABS, L2, REL, SIGNAL, SIZE, TOKENS, VOCAB, compare, difference
from fixtures import require


def load_rows(raw):
    require(len(raw) == SIZE, f"expected {SIZE} bytes, got {len(raw)}")
    rows = list(struct.iter_unpack(f"<{VOCAB}f", raw))
    require(all(all(map(math.isfinite, r)) and max(r) - min(r) > SIGNAL for r in rows),
            "nonfinite or low-span rows")
    require(len(set(rows)) == len(TOKENS), "duplicate rows")
    return rows


def flatten(rows):
    return [x for row in rows for x in row]


def metric(ref, cand, delta=False):
    result = compare(ref, cand, delta=delta)
    for r, c, row in zip(ref, cand, result["rows"]):
        norm = math.hypot(*r)
        row["component_violations"] = sum(abs(a - b) > ABS + REL * abs(a) for a, b in zip(r, c))
        row["absolute_l2_error"] = math.dist(r, c)
        if delta:
            row.update(relative_l2=math.dist(r, c) / norm if norm else None,
                       reference_l2=norm, candidate_l2=math.hypot(*c),
                       reference_max_abs=max(map(abs, r)), candidate_max_abs=max(map(abs, c)))
    r, c = flatten(ref), flatten(cand)
    norm = math.hypot(*r)
    result.update(pooled_relative_l2=math.dist(r, c) / norm if norm else None,
                  max_abs=max(row["max_abs"] for row in result["rows"]),
                  component_violations=sum(row["component_violations"] for row in result["rows"]))
    return result


def evaluate(streams, report):
    rows = {name: load_rows(raw) for name, raw in streams.items()}
    ref, baseline = rows["upstream-packed"], rows["upstream-twin"]
    raw, prepared, twin = (rows[name] for name in ("rust-raw", "rust-prepared", "rust-twin"))
    ref_delta, raw_delta, prep_delta = (
        difference(ref, baseline), difference(raw, twin), difference(prepared, twin)
    )
    direct = report["direct"] = {"raw": metric(ref, raw), "prepared": metric(ref, prepared),
                                 "twin": metric(baseline, twin)}
    delta = report["packed_minus_twin"] = {"raw": metric(ref_delta, raw_delta, delta=True),
                                          "prepared": metric(ref_delta, prep_delta, delta=True)}
    signal = max(map(abs, flatten(ref_delta)))
    report["controls"] = {
        "rust_raw_matches_twin_bits": streams["rust-raw"] == streams["rust-twin"],
        "twin_f32_parity": direct["twin"]["passing_rows"] == len(TOKENS),
        "upstream_delta_max_abs": signal,
        "upstream_delta_sensitive": signal > ABS,
    }
    diffs = [p["relative_l2"] - r["relative_l2"]
             for r, p in zip(direct["raw"]["rows"], direct["prepared"]["rows"])]
    a, b = delta["raw"]["pooled_relative_l2"], delta["prepared"]["pooled_relative_l2"]
    decision = report["decision"] = {
        "direct_prepared_better_rows": sum(d < 0 for d in diffs),
        "direct_prepared_worse_rows": sum(d > 0 for d in diffs),
        "direct_prepared_tied_rows": sum(d == 0 for d in diffs),
        "direct_pooled_improved": direct["prepared"]["pooled_relative_l2"] < direct["raw"]["pooled_relative_l2"],
        "delta_pooled_improved": a is not None and b is not None and b < a,
    }
    controls = report["controls"]
    if not all(controls[k] for k in ("rust_raw_matches_twin_bits", "twin_f32_parity", "upstream_delta_sensitive")):
        return "inconclusive-control"
    if (decision["direct_prepared_better_rows"] == len(TOKENS)
            and decision["direct_pooled_improved"] and decision["delta_pooled_improved"]):
        return "supports-expectation"
    return "no-consistent-improvement"
