#!/usr/bin/env python3
"""Conditional offline comparison of one preregistered matched stratum.

The check compares two or more declared configuration profiles on matched
offline receipts and reports conditional descriptive differences. It is not a
selector, a certifier or an authorization: no bundle, command-line flag,
caller-supplied digest or self-declared label can produce a default, a winner,
a recommendation or a numerical policy value. Exit 0 means only that a
conditional comparison was reported. Read PROTOCOL.md.

Entry point: compare_only. Occupancy, contention and admission order share one
normalized event model built from per-request ingress, enqueue, claim and
terminal instants.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

PROTOCOL = "daflash-t13-v2"
AXES = ("W", "S", "Q")
KINDS = {"hardware-measurement", "synthetic"}
CLASSES = {"short", "medium", "long"}
OUTCOMES = {"completed", "refused", "expired", "cancelled", "failed", "unfinished"}
LATENCIES = ("first_ns", "done_ns", "gap_ns")
VALIDITY = {"identity", "offered_trace", "clock_and_load", "complete_trace", "raw_artifacts"}
INVARIANTS = {"epoch_and_drain", "quota_accounting", "offered_stratum_witness", "wire_semantics"}
FIELDS = {
    "engine": "binary build harness",
    "model": "weights tokenizer_template adapters context_rope",
    "environment": "machine runtime topology placement power_load",
    "workload": "corpus route arrival slots output_limit sampling",
    "policy": "quality thinking speculation cache tuner",
}
# Row phases are timestamps on one monotonic clock, not durations or summaries.
# ready_ns is the validated-ready ingress that assigns the FIFO position;
# queued_ns is the pending-enqueue instant; admitted_ns is the successful claim.
PHASES = ("accepted_ns", "ready_ns", "queued_ns", "admitted_ns")
NOT_PROVIDED = ("default", "recommendation", "winner", "ranking", "certification", "qualification",
                "authorization", "provenance", "measurement", "numerical_policy_value")
EXTERNAL = (
    "target qualification: original-pack G1 and authorized G2 on the exact engine/model/route",
    "independent oracle evidence for the expected outputs and counts",
    "operator authorization, host lease and benchmark ledger reservation for any run",
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fields(obj, keys, name):
    require(isinstance(obj, dict) and set(obj) == set(keys), f"{name}: wrong fields")


def integer(value, minimum=0):
    require(type(value) is int and value >= minimum, f"expected integer >= {minimum}")
    return value


def sha(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "expected SHA-256")
    return value


def digest(value):
    data = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def duplicate_free(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def load(path, expected):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == sha(expected), f"digest mismatch: {path}")
    obj = json.loads(raw, object_pairs_hook=duplicate_free)
    digest(obj)  # Reject nonfinite JSON values wherever they occur.
    return obj


def passed(checks, names, where):
    """Self-declared booleans: a false blocks the run, a true is not evidence."""
    fields(checks, names, where)
    require(all(x is True for x in checks.values()), f"failed {where}")


def validate_plan(p):
    fields(p, "protocol kind axis capacity profiles H_ns D_ns Bcpu Bq Tq_ns offered_concurrency "
              "saturated min_gain_bps min_gain_tokens boundary_ns jitter_ns slo_ns identity blocks "
              "qualification_sha256".split(), "plan")
    require(p["protocol"] == PROTOCOL and p["kind"] in KINDS and p["axis"] in AXES, "wrong protocol/kind/axis")
    cap, h = integer(p["capacity"], 1), integer(p["H_ns"], 1)
    integer(p["D_ns"], h)
    for name in ("Bcpu", "Bq", "Tq_ns", "offered_concurrency", "min_gain_bps", "min_gain_tokens"):
        integer(p[name], 1)
    require(p["Tq_ns"] <= p["D_ns"], "admission deadline must fit the run horizon")
    require(integer(p["boundary_ns"]) < h, "boundary guard must be smaller than the window")
    require(p["offered_concurrency"] in {1, 4} or p["offered_concurrency"] > 4, "wrong offered concurrency")
    require(type(p["saturated"]) is bool, "saturated must be boolean")
    require(not p["saturated"] or p["offered_concurrency"] > max(4, cap),
            "saturation stratum must offer >4 and >capacity")
    for name in ("jitter_ns", "slo_ns"):
        fields(p[name], LATENCIES, name)
        for key in LATENCIES:
            integer(p[name][key], int(name == "slo_ns"))
    fields(p["identity"], FIELDS, "identity")
    for group, keys in FIELDS.items():
        fields(p["identity"][group], keys.split(), group)
        require(all(x is not None and x != "" for x in p["identity"][group].values()), f"incomplete {group}")
    integer(p["identity"]["workload"]["output_limit"], 1)
    tuner = p["identity"]["policy"]["tuner"]
    require(isinstance(tuner, dict) and "t13" not in tuner, "expected frozen tuner object without t13")
    sha(p["identity"]["engine"]["binary"])
    for profile in p["profiles"]:
        fields(profile, AXES, "profile")
        w, s, _ = (integer(profile[a], int(a != "Q")) for a in AXES)
        require(w <= s <= cap, "must have W <= S <= capacity")
    profiles = p["profiles"]
    k = len(profiles)
    axis = p["axis"]
    require(k >= 2 and all(len({f[a] for f in profiles}) == (k if a == axis else 1) for a in AXES),
            "one variable and distinct settings required")
    require(axis != "W" or k == profiles[0]["S"], "incomplete W sweep")
    require(axis != "Q" or any(f["Q"] == 0 for f in profiles), "Q sweep needs Q=0 control")
    blocks = p["blocks"]
    n = len(blocks)
    require(n >= 8 and n % 2 == 0 and (1 << (n//2)) >= 20 * k * (k - 1),
            "not enough mirrored replicate pairs")
    if p["kind"] == "synthetic":
        require(p["qualification_sha256"] is None, "synthetic plan must not claim qualification")
    else:
        sha(p["qualification_sha256"])
    seeds, population = set(), Counter()
    for i, block in enumerate(blocks):
        fields(block, ("seed", "order", "offered"), "block")
        seed = integer(block["seed"])
        require(seed not in seeds, "reused block seed")
        seeds.add(seed)
        order = [integer(x) for x in block["order"]]
        require(sorted(order) == list(range(k)), "missing/extra arm in block order")
        require(i % 2 == 0 or order == blocks[i-1]["order"][::-1], "block order not mirrored")
        offered = block["offered"]
        require(isinstance(offered, dict) and offered, "missing offered cohort")
        for spec in offered.values():
            fields(spec, "at_ns input_sha256 class prompt_tokens tokens output_sha256 finish".split(), "offer")
            require(integer(spec["at_ns"]) < h, "offered outside window")
            require(spec["class"] in CLASSES, "invalid prompt class")
            population[spec["class"]] += 1
            integer(spec["prompt_tokens"], 1)
            limit = p["identity"]["workload"]["output_limit"]
            tokens = integer(spec["tokens"], 2)
            require(tokens <= limit and (spec["finish"] == "stop" or
                    (spec["finish"] == "length" and tokens == limit)), "invalid oracle count/finish")
            sha(spec["input_sha256"])
            sha(spec["output_sha256"])
        wave_sizes = Counter(v["at_ns"] for v in offered.values())
        require(wave_sizes[0] == p["offered_concurrency"] and max(wave_sizes.values()) == wave_sizes[0],
                "wrong open-loop wave sizes")
        if p["saturated"]:
            require(len(wave_sizes) >= 2 and {v["class"] for v in offered.values()} == CLASSES,
                    "saturated block requires repeated waves with all length classes")
    require(p["kind"] == "synthetic" or (population["long"] > 0 and min(population.values()) >= 100),
            "need >=100 offers per represented length class (including long) at p99")


def manifest(p, i, arm):
    profile, block = p["profiles"][arm], p["blocks"][i]
    base = p["identity"]
    frozen = {k: v for k, v in p.items() if k not in {"blocks", "identity", "profiles", "qualification_sha256"}}
    return {
        **base, "schema": 1,
        "workload": {**base["workload"], "slots": profile["S"], "arrival": {
            "schedule": base["workload"]["arrival"], "offered_sha256": digest(block["offered"]),
        }},
        "policy": {**base["policy"], "tuner": {**base["policy"]["tuner"], "t13": {
            "condition": frozen, "profile": profile,
        }}},
        "trial": {"kind": p["kind"], "protocol": PROTOCOL, "seed": block["seed"], "replicate": i+1},
    }


def pending_overlap(intervals):
    """Peak number of half-open pending intervals alive at one instant.

    Intervals are `[enqueue, end)`. An end and a start at the same timestamp do
    not overlap, so ends are applied before starts at a tie: `[4,7)` and `[7,8)`
    peak at one, not two.
    """
    points = []
    for start, end in intervals:
        if start < end:
            points.append((start, 1))
            points.append((end, -1))
    points.sort()  # (instant, delta): an end (-1) precedes a start (+1) at a tie.
    live = peak = 0
    for _, delta in points:
        live += delta
        peak = max(peak, live)
    return peak


def admission_order(events):
    """Compare every successful claim with requests that were still pending.

    One shared event record per request: ingress, enqueue (or None for a direct
    claim), claim (or None), and end (the claim, else the terminal). Occupancy
    and order are separate observations. Overlapping pending intervals establish
    contention only. Order comes from claim instants checked against older queued
    entries, including a request that claims directly without an enqueue and an
    entry that is still waiting when a younger request claims. A tied instant is
    not evidence in either direction: without a trusted sequence it is reported
    unknown, never as consistent or violated, and JSON or request-ID order is
    never used as a substitute.
    """
    queued = [row for row in events if row["enqueue"] is not None]
    claims = [row for row in events if row["claim"] is not None]
    ordered, inverted, ambiguous = 0, set(), set()
    for row in claims:
        at = row["claim"]
        for other in queued:
            if other is row or other["ingress"] >= row["ingress"]:
                continue
            if other["enqueue"] < at < other["end"]:
                # The older request had entered the queue and was definitely still
                # waiting: a direct or queued claim ahead of it is a bypass.
                inverted.add(f"{other['request']} vs {row['request']} (older still pending)")
            elif other["enqueue"] == at < other["end"]:
                ambiguous.add(f"{other['request']} vs {row['request']} (enqueue tied with claim)")
    for i, a in enumerate(queued):
        for b in queued[i + 1:]:
            if a["ingress"] == b["ingress"] or a["claim"] is None or b["claim"] is None:
                continue
            if not (a["enqueue"] < b["claim"] and b["enqueue"] < a["claim"]):
                continue  # The pending intervals never overlap: no contested decision.
            older, younger = (a, b) if a["ingress"] < b["ingress"] else (b, a)
            if older["claim"] < younger["claim"]:
                ordered += 1
            elif older["claim"] == younger["claim"]:
                ambiguous.add(f"{older['request']} vs {younger['request']} (claims tied)")
    if inverted:
        return "violated", ordered, sorted(inverted), sorted(ambiguous)
    if ambiguous:
        return "unknown", ordered, [], sorted(ambiguous)
    return ("consistent" if ordered else "vacuous"), ordered, [], []


def summarize(p, i, arm, run):
    fields(run, "manifest key attempt raw_sha256 checks invariants peak end settled_ns rows".split(), "run")
    key = digest(manifest(p, i, arm))
    require(digest(run["manifest"]) == key == run["key"], "unmatched manifest or key")
    integer(run["attempt"], 1)
    sha(run["raw_sha256"])
    passed(run["checks"], VALIDITY, "receipt validity")
    fields(run["invariants"], INVARIANTS, "invariants")
    failures = [name for name, ok in run["invariants"].items() if ok is not True]
    profile = p["profiles"][arm]
    limits = {**profile, "Bcpu": p["Bcpu"], "Bq": p["Bq"] if profile["Q"] else 0}
    fields(run["peak"], limits, "peak")
    fields(run["end"], limits, "end")
    for name, cap in limits.items():
        if integer(run["peak"][name]) > cap or integer(run["end"][name]) != 0:
            failures.append(f"quota/drain: {name}")
    if p["saturated"] and any(run["peak"][a] != profile[a] for a in ("W", "S")):
        failures.append("saturation did not exercise W and S")
    settled = integer(run["settled_ns"], 1)
    if settled > p["D_ns"]:
        failures.append("drain overdue")
    offered = p["blocks"][i]["offered"]
    fields(run["rows"], offered, "offered request IDs")
    counts, reasons, tokens_by_outcome, returned_by_outcome, phase_counts = (Counter() for _ in range(5))
    by_class = {c: Counter() for c in CLASSES}
    values, events = {}, []
    window = total = lower = upper = 0
    boundary = p["boundary_ns"]
    deadline_gap = p["Tq_ns"]
    for request, row in run["rows"].items():
        spec = offered[request]
        fields(row, "offer_sha256 outcome reason commits_ns terminal_ns output_sha256 usage_prompt "
                    "usage_completion accepted_ns ready_ns queued_ns admitted_ns content_ns returned_tokens".split(), "row")
        require(row["offer_sha256"] == digest(spec), "offered work mismatch")
        outcome = row["outcome"]
        require(outcome in OUTCOMES and isinstance(row["reason"], str) and row["reason"], "bad outcome/reason")
        at = spec["at_ns"]
        end = integer(row["terminal_ns"], at)
        ts = [integer(t, at) for t in row["commits_ns"]]
        require(ts == sorted(ts) and (not ts or ts[-1] <= end) and end <= settled, "invalid event order")
        phases = [row[k] for k in PHASES]
        phase_counts.update(name for name, value in zip(PHASES, phases) if value is not None)
        accepted, ready, queued, admitted = phases
        observed = [integer(t, at) for t in phases if t is not None]
        require(observed == sorted(observed) and all(t <= end for t in observed) and
                (ready is None or accepted is not None) and
                (queued is None or ready is not None) and
                (admitted is None or ready is not None) and
                (not ts or (admitted is not None and ts[0] >= admitted)),
                "invalid admission phases")
        # Accepted queued requests: validated-ready ingress and successful claim
        # are separate observed timestamps on one clock. The deadline is
        # ingress + Tq, and a claim must be strictly before it.
        if admitted is not None:
            require(admitted >= ready, f"{request}: claim before validated ingress")
        if queued is not None:
            require(profile["Q"] > 0, f"{request}: queued in a Q=0 profile")
            require(ready <= queued, f"{request}: enqueue before validated ingress")
            require(ready + deadline_gap < (1 << 63), f"{request}: admission deadline overflow")
            if admitted is not None:
                require(queued < admitted,
                        f"{request}: enqueue and claim are not distinguishable in this clock")
                if not admitted < ready + deadline_gap:
                    failures.append(f"{request}: claim at or after the admission deadline")
            elif outcome == "expired" and end < ready + deadline_gap:
                failures.append(f"{request}: expired before its admission deadline")
        # Every request joins the shared event model, with or without a pending
        # entry: a direct claim must still be checked against older waiters.
        events.append({"request": request, "ingress": ready, "enqueue": queued,
                       "claim": admitted, "end": admitted if admitted is not None else end})

        content = row["content_ns"]
        require(content is None or (ts and ts[0] <= integer(content) <= end), "invalid first content event")
        returned = integer(row["returned_tokens"])
        require(returned <= len(ts), "returned more tokens than committed")
        require(outcome not in {"refused", "expired"} or admitted is None, "admitted row marked refused/expired")
        counts[outcome] += 1
        reasons[f"{outcome}/{row['reason']}"] += 1
        by_class[spec["class"]][outcome] += 1
        tokens_by_outcome[outcome] += len(ts)
        returned_by_outcome[outcome] += returned
        total += len(ts)
        window += sum(t < p["H_ns"] for t in ts)
        lower += sum(t + boundary < p["H_ns"] for t in ts)
        upper += sum(t - boundary < p["H_ns"] for t in ts)
        if outcome != "completed":
            failures.append(f"{request}: {outcome}/{row['reason']}")
            continue
        if not (len(ts) == returned == spec["tokens"] == integer(row["usage_completion"]) and
                integer(row["usage_prompt"]) == spec["prompt_tokens"] and
                row["output_sha256"] == spec["output_sha256"] and row["reason"] == spec["finish"]):
            failures.append(f"{request}: oracle/usage/finish mismatch")
            continue
        gaps = [b-a for a, b in zip(ts, ts[1:])]
        metrics = dict(zip(LATENCIES, (ts[0]-at, end-at, max(gaps))))
        if content is not None and content-at > p["slo_ns"]["first_ns"]:
            failures.append(f"{request}: first content SLO")
        values[request] = {"class": spec["class"], "metrics": metrics, "gaps": gaps,
                           "content_wait_ns": None if content is None else content-at,
                           "queued_wait_ns": None if queued is None or admitted is None else admitted-queued,
                           "admission_wait_ns": None if admitted is None else admitted-at,
                           "completion_tokens": len(ts)}
        failures.extend(f"{request}: {name} SLO" for name, value in metrics.items() if value > p["slo_ns"][name])
    # Declared queue occupancy is a cross-check only: raw pending timestamps must
    # agree with it, and a declared peak alone never establishes a waiter.
    waiters = [row for row in events if row["enqueue"] is not None]
    overlap = pending_overlap([(row["enqueue"], row["end"]) for row in waiters])
    declared = run["peak"]["Q"]
    peak_agrees = declared == overlap
    if not peak_agrees:
        failures.append(f"declared queue peak {declared} disagrees with observed occupancy {overlap}")
    order, ordered, inverted, ambiguous = admission_order(events)
    failures.extend(f"admission order inverted: {pair}" for pair in inverted)
    failures.sort()  # Report content must not depend on the input row order.
    return {"window_tokens": window, "window_lower": lower, "window_upper": upper, "all_tokens": total,
            "settled_ns": settled, "counts": counts, "by_class": by_class, "reasons": reasons,
            "phase_counts": phase_counts, "peak": run["peak"], "end": run["end"],
            "key": key, "attempt": run["attempt"], "raw_sha256": run["raw_sha256"],
            "tokens_by_outcome": tokens_by_outcome, "returned_by_outcome": returned_by_outcome,
            "values": values, "failures": failures,
            "witness": {
                "queue": {"pending_waiters": len(waiters), "max_pending_overlap": overlap,
                          "contested": overlap >= 2, "declared_peak_q": declared,
                          "declared_peak_q_agrees": peak_agrees, "admission_order": order,
                          "admission_order_ordered_pairs": ordered,
                          "admission_order_unknown": ambiguous},
                "turn": "not-available: the bundle carries no per-grant prefill ticket timestamps",
            }}


def tails(samples):
    values = sorted(samples)
    if not values:
        return {"n": 0}
    return {"n": len(values), **{f"p{p}": values[(len(values)*p+99)//100-1] for p in (50, 95, 99, 100)}}


def latency_report(values):
    result = {}
    for cls in ("all", *sorted(CLASSES)):
        rows = [row for row in values if cls == "all" or row["class"] == cls]
        result[cls] = {
            **{metric: tails(row["metrics"][metric] for row in rows) for metric in LATENCIES},
            "all_gaps_ns": tails(gap for row in rows for gap in row["gaps"]),
            "admission_wait_ns": tails(row["admission_wait_ns"] for row in rows if row["admission_wait_ns"] is not None),
            "queued_wait_ns": tails(row["queued_wait_ns"] for row in rows if row["queued_wait_ns"] is not None),
            "content_wait_ns": tails(row["content_wait_ns"] for row in rows if row["content_wait_ns"] is not None),
            "request_tok_per_s": tails(row["completion_tokens"] * 1e9 / row["metrics"]["done_ns"]
                                       for row in rows if row["metrics"]["done_ns"] > 0),
        }
    return result


def guarded(p, a, b):
    """True when arm a shows no material drain, latency or per-request regression against b."""
    gain = p["min_gain_bps"]
    slack = p["jitter_ns"]
    if a["settled_ns"] * 10_000 > b["settled_ns"] * (10_000 + gain):
        return False
    if set(a["values"]) != set(b["values"]):
        return False
    for req, row in a["values"].items():
        peer = b["values"][req]
        for metric, value in row["metrics"].items():
            if value > peer["metrics"][metric] + slack[metric]:
                return False
        content, ref_content = row["content_wait_ns"], peer["content_wait_ns"]
        if (content is None) != (ref_content is None) or (
            content is not None and content > ref_content + slack["first_ns"]
        ):
            return False
        if any(g > ref + slack["gap_ns"] for g, ref in zip(row["gaps"], peer["gaps"])):
            return False
    return True


def window_gain(p, a, b):
    """a's lower window count clears b's upper count by both frozen floors."""
    low, high = a["window_lower"], b["window_upper"]
    return low - high >= p["min_gain_tokens"] and low * 10_000 > high * (10_000 + p["min_gain_bps"])


def relation(p, block, x, y):
    """Describe one block for the unordered pair (x, y) without preferring either arm."""
    gain_x, gain_y = window_gain(p, block[x], block[y]), window_gain(p, block[y], block[x])
    guarded_x, guarded_y = guarded(p, block[x], block[y]), guarded(p, block[y], block[x])
    if gain_x and guarded_x:
        return "a_materially_higher"
    if gain_y and guarded_y:
        return "b_materially_higher"
    if gain_x or gain_y:
        return "mixed_tradeoff"  # A window-token gain paid for with a latency or drain regression.
    if guarded_x and guarded_y:
        return "equivalent_within_bounds"
    if guarded_x:
        return "b_materially_lower"
    if guarded_y:
        return "a_materially_lower"
    return "mixed_tradeoff"


def conditional_differences(p, blocks):
    arms = len(p["profiles"])
    result = []
    for x in range(arms):
        for y in range(x + 1, arms):
            observed = [relation(p, block, x, y) for block in blocks]
            counts = Counter(observed)
            waiting = [block[a]["witness"]["queue"]["pending_waiters"] for block in blocks
                       for a in (x, y) if p["profiles"][a]["Q"] > 0]
            result.append({
                "arms": [x, y],
                "settings": {str(x): p["profiles"][x], str(y): p["profiles"][y]},
                "blocks": len(blocks),
                "relation_by_block": dict(sorted(counts.items())),
                "relation": observed[0] if len(counts) == 1 else "inconsistent",
                "window_tokens": {str(a): {"min": min(block[a]["window_tokens"] for block in blocks),
                                           "max": max(block[a]["window_tokens"] for block in blocks),
                                           "total": sum(block[a]["window_tokens"] for block in blocks)}
                                  for a in (x, y)},
                "settled_ns": {str(a): {"min": min(block[a]["settled_ns"] for block in blocks),
                                        "max": max(block[a]["settled_ns"] for block in blocks)}
                               for a in (x, y)},
                "basis": "observed: per-request commit and terminal timestamps under the frozen floors",
                "attribution": {
                    "queue": "witnessed" if waiting and all(n > 0 for n in waiting) else "not-exercised",
                    "turn": "not-available",
                },
            })
    return result


def evaluate(p, plan_sha, bundle):
    validate_plan(p)
    fields(bundle, ("plan_sha256", "kind", "blocks"), "bundle")
    require(bundle["plan_sha256"] == plan_sha and bundle["kind"] == p["kind"], "bundle/plan mismatch")
    require(len(bundle["blocks"]) == len(p["blocks"]), "missing/extra replicate blocks")
    blocks, seen = [], set()
    for i, actual in enumerate(bundle["blocks"]):
        fields(actual, ("order", "runs"), "observed block")
        order = p["blocks"][i]["order"]
        require([integer(x) for x in actual["order"]] == order, "unmatched block order")
        require(len(actual["runs"]) == len(order), "incomplete block")
        block = {}
        for arm, run in zip(order, actual["runs"]):
            block[arm] = summarize(p, i, arm, run)
            raw = run["raw_sha256"]
            require(raw not in seen, "duplicate raw receipt")
            seen.add(raw)
        blocks.append(block)
    failures = [f"block {i} arm {arm}: {why}" for i, block in enumerate(blocks)
                for arm, report in sorted(block.items()) for why in report["failures"]]
    queue_exercised = {f"block {i} arm {arm}": report["witness"]["queue"]["pending_waiters"] > 0
                       for i, block in enumerate(blocks) for arm, report in block.items()
                       if p["profiles"][arm]["Q"] > 0}
    differences = None if failures else conditional_differences(p, blocks)
    if failures:
        verdict, reason = "inconclusive", "service, deadline, occupancy or order gate failed"
    elif p["kind"] == "synthetic":
        verdict, reason = "inconclusive", "synthetic label: annotated logic fixture only, no measurement evidence"
    elif p["axis"] == "Q" and (not queue_exercised or not all(queue_exercised.values())):
        verdict, reason = "inconclusive", "positive Q not exercised: no observed pending waiter in a positive-Q arm"
    else:
        if any(d["relation"] in {"mixed_tradeoff", "inconsistent"} for d in differences):
            verdict, reason = "inconclusive", "incomparable tradeoff or block-dependent difference needs an owner policy"
        elif all(d["relation"] == "equivalent_within_bounds" for d in differences):
            verdict, reason = "inconclusive", "no material difference within the declared bounds"
        else:
            verdict, reason = "conditional", "observed conditional differences; no default or authorization"
    pooled = {a: [] for a in range(len(p["profiles"]))}
    reports = []
    for block in blocks:
        per_arm = {}
        for arm, report in sorted(block.items()):
            values = report.pop("values").values()
            pooled[arm].extend(values)
            per_arm[arm] = {**report, "settings": p["profiles"][arm],
                            "window_tok_per_s": report["window_tokens"] * 1e9 / p["H_ns"],
                            "drain_tok_per_s": report["all_tokens"] * 1e9 / report["settled_ns"],
                            "completed_oracle_match_only": latency_report(values)}
        reports.append(per_arm)
    return {
        "protocol": PROTOCOL,
        "verdict": verdict,
        "reason": reason,
        "axis": p["axis"],
        "kind": p["kind"],
        "kind_is_self_declared": True,
        "plan_sha256": plan_sha,
        "qualification_sha256": p["qualification_sha256"],
        "qualification_state": "declared by the plan; not loaded, verified or required by this tool",
        "scope": {
            "provides": ["conditional descriptive differences between declared configurations on matched receipts"],
            "does_not_provide": list(NOT_PROVIDED),
            "external_evidence_required": list(EXTERNAL),
        },
        "evidence_classes": {
            "structural": ["plan and bundle shape", "manifest/key match", "caller file digests",
                           "offered coverage", "phase order", "quota upper bounds"],
            "observed": ["per-offer ingress/enqueue/claim timestamps", "commit and terminal timestamps",
                         "expectation matches", "pending overlap and admission order from timestamps"],
            "asserted_only": ["checks", "invariants", "peak/end counters", "kind label", "qualification_sha256"],
        },
        "conditional_differences": differences,
        "failures": failures,
        "blocks": reports,
        "pooled_by_arm_completed_oracle_match_only": {a: latency_report(rows) for a, rows in pooled.items()},
        "limitations": [
            "Caller-supplied digests bind file bytes only; this tool cannot establish provenance or that a raw receipt exists.",
            "Self-declared checks, invariants, counter peaks and the kind label are used only as fail-closed cross-checks.",
            "Queue conclusions use per-offer timestamps; aggregate counters alone yield no attribution, and declared counts must agree with observed occupancy.",
            "No per-grant prefill ticket timestamps are carried, so no turn/prefill FIFO claim is made; admission order is observed only from claim instants against older queued entries, and a tied instant is reported unknown.",
            "A conditional difference is not a recommendation, default, qualification, certification or authorization, and no numerical policy value is implied.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("bundle")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--qualification", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        require(args.qualification is None,
                "qualification is separate external evidence; this tool does not load, verify or accept it")
        plan = load(args.plan, args.plan_sha256)
        bundle = load(args.bundle, args.bundle_sha256)
        report = evaluate(plan, args.plan_sha256, bundle)
    except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError) as error:
        print(json.dumps({"verdict": "invalid", "reason": str(error)}, sort_keys=True))
        return 2
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return {"conditional": 0, "inconclusive": 1}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
