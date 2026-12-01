#!/usr/bin/env python3
"""Measure warm CPU vision encoding and its effect on a pinned `daflash eval`."""

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time


CELLS = (64, 256, 1024)
REPEATS = 5
IDS = "9707,279,10188,13,758,9707,264,248044,1234,248046,345,9707"


def percentile(values, q):
    if not values or not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("expected positive finite samples")
    return sorted(values)[math.ceil(q * len(values)) - 1]


def summary(values):
    high = percentile(values, 1)
    if len(values) == 1:
        return {"n": 1, "single_ms": high}
    return {"n": len(values), "p50_ms": statistics.median(values),
            "p95_ms": percentile(values, .95), "min_ms": min(values), "max_ms": high}


def pinned(cores, *argv):
    return ["taskset", "-c", ",".join(map(str, cores)), *map(str, argv)]


@contextlib.contextmanager
def vision(args, cores):
    env = {**os.environ, "DAFLASH_MMPROJ": str(args.projector),
           "DAFLASH_VISION_CORES": ",".join(map(str, cores))}
    with subprocess.Popen(
        pinned(cores, args.runner, "--exact", "vision::reference::benchmark_fixture", "--ignored", "--nocapture"),
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        pass_fds=args.leases, bufsize=1,
    ) as child:
        def read(marker):
            for line in child.stdout:
                prefix, found, values = line.partition(marker)
                if found and (not prefix or prefix.endswith(" ... ")):
                    return (found + values).strip()
            raise RuntimeError(f"vision runner ended before {marker}: {child.wait()}")

        def encode(tokens):
            side = math.isqrt(tokens) * 32
            child.stdin.write(f"{side}\n")
            child.stdin.flush()
            _, reported, start, end = read("vision-sample ").split()
            start, end = int(start), int(end)
            if int(reported) != tokens or end <= start:
                raise RuntimeError(f"invalid vision sample: {reported} {start} {end}")
            return start, end

        try:
            read("vision-ready")
            yield encode
        finally:
            child.stdin.close()
            if child.wait() != 0:
                raise RuntimeError("vision runner failed")


def scaling(args):
    results = []
    for tokens in args.cells:
        side = 32 * math.isqrt(tokens)
        rgb = args.fixtures / f"{tokens}.rgb"
        for threads in args.threads:
            results.extend(pair(args, rgb, side, side, tokens, tokens, tokens, threads))
    return results


def timed_eval(args, encode=None):
    """Timestamp the existing eval CLI's completion line after each actual step."""
    tokens = IDS.split(",")
    stamps = []
    intervals = []
    stop = threading.Event()
    failed = []
    active = None

    def load():
        try:
            while not stop.is_set():
                intervals.append(encode(args.tokens))
        except Exception as error:
            failed.append(error)

    command = pinned(args.decode_cores, args.eval, "eval", args.pack, "--weight-budget-gib", 88,
                     "--mmap-weights", "--tokens", IDS)
    digest = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=1, text=True,
                          pass_fds=args.leases) as child:
        try:
            for line in child.stdout:
                now = time.monotonic_ns()
                if line.startswith("position="):
                    fields = dict(part.split("=", 1) for part in line.split())
                    i = len(stamps)
                    if int(fields["position"]) != i + 1 or fields["consumed"] != tokens[i]:
                        raise RuntimeError(f"unexpected eval position: {line!r}")
                    stamps.append(now)
                    if encode is not None and i == 0:
                        active = threading.Thread(target=load)
                        active.start()
                elif line.startswith("final_logits_f32le_sha256="):
                    digest = line.strip().split("=", 1)[1]
            if child.wait() != 0 or len(stamps) != len(tokens) or not digest:
                raise RuntimeError("eval did not complete the explicit-token fixture")
        finally:
            stop.set()
            if active is not None:
                active.join()
    if failed:
        raise RuntimeError("concurrent vision failed") from failed[0]

    # Discard the first two completions: no load time or startup interference.
    rows = list(zip(stamps[1:-1], stamps[2:]))
    times = [(b - a) / 1e6 for a, b in rows]
    coverage = None
    if encode is not None:
        coverage = [sum(max(0, min(b, end) - max(a, start)) for start, end in intervals) / (b - a)
                    for a, b in rows]
        if min(coverage) < .95:
            raise RuntimeError(f"insufficient active vision overlap: {coverage}")
    return {"digest": digest, "raw_ms": times, "overlap": coverage,
            "vision_encodes": len(intervals), "loadavg": os.getloadavg(), **summary(times)}


def isolation(args):
    rows = []
    # Alternate on identical decode affinity; only B starts the vision stream.
    for label in ("alone", "with_vision", "alone", "with_vision"):
        before = os.getloadavg()
        if label == "alone":
            result = timed_eval(args)
        else:
            with vision(args, args.cores) as encode:
                encode(args.tokens)
                result = timed_eval(args, encode)
        result.update(arm=label, loadavg_before=before)
        rows.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
    if len(set(row["digest"] for row in rows)) != 1:
        raise RuntimeError("eval outputs changed between arms")
    return {"arms": rows, "summary": {
        arm: summary([x for row in rows if row["arm"] == arm for x in row["raw_ms"]])
        for arm in ("alone", "with_vision")}}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resident_kib(pid):
    fields = {"VmHWM", "VmRSS", "RssAnon"}
    return {name: int(value.split()[0]) for line in Path(f"/proc/{pid}/status").read_text().splitlines()
            if (name := line.partition(":")[0]) in fields and (value := line.partition(":")[2])}


@contextlib.contextmanager
def timing_engine(cmd, env, args, engine, cores, label):
    log = args.output.with_name(f"{args.output.stem}-{label}-{engine}.stderr")
    with log.open("w") as err, subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
        text=True, bufsize=1, pass_fds=args.leases,
    ) as child:
        def read(marker):
            for line in child.stdout:
                prefix, found, fields = line.partition(marker)
                if found and (not prefix or prefix.endswith(" ... ")):
                    return fields.split()
            raise RuntimeError(f"{label}/{engine} stopped before {marker}; see {log}")

        def encode(tokens):
            utc_start_ns = time.time_ns()
            before = os.getloadavg()
            child.stdin.write("encode\n")
            child.stdin.flush()
            count, latency = read("vision-ms ")
            value = float(latency)
            if int(count) != tokens or not math.isfinite(value) or value <= 0:
                raise RuntimeError(f"invalid timing sample: {count} {latency}")
            return {"ms": value, "utc_start_ns": utc_start_ns, "utc_end_ns": time.time_ns(),
                    "loadavg_before": before, "loadavg_after": os.getloadavg()}

        try:
            before = os.getloadavg()
            (startup,) = read("vision-load-ms ")
            startup = percentile([float(startup)], 1.0)
            print(json.dumps({"startup": label, "engine": engine, "cores": cores,
                              "load_ms": startup, "loadavg_before": before,
                              "loadavg_after": os.getloadavg()}), flush=True)
            yield startup, encode, log, lambda: resident_kib(child.pid)
        finally:
            child.stdin.close()
            if child.wait():
                raise RuntimeError(f"{label}/{engine} failed; see {log}")


def pair(args, rgb, w, h, lo, hi, tokens, threads):
    cores = args.cores[:threads]
    env = {**os.environ, "DAFLASH_MMPROJ": str(args.projector), "DAFLASH_RGB": str(rgb),
           "DAFLASH_RGB_WIDTH": str(w), "DAFLASH_RGB_HEIGHT": str(h),
           "DAFLASH_MIN_TOKENS": str(lo), "DAFLASH_MAX_TOKENS": str(hi),
           "DAFLASH_VISION_CORES": ",".join(map(str, cores)), "DAFLASH_VISION_TIMING": "interactive"}
    commands = {
        "rust": pinned(cores, args.runner, "--exact", "vision::reference::matched_timing", "--ignored", "--nocapture"),
        "llama": pinned(cores, args.reference, args.projector, rgb, w, h, lo, hi, threads, "/dev/null"),
    }
    arms = tuple(commands)
    label = f"{rgb.stem}-{threads}t"
    with contextlib.ExitStack() as stack:
        workers = {engine: stack.enter_context(timing_engine(cmd, env, args, engine, cores, label))
                   for engine, cmd in commands.items()}
        samples = {engine: [] for engine in arms}
        # Alternate throughout the cell; reverse the initial arm between cells.
        order = arms if threads < 6 else arms[::-1]
        for i in range(args.repeats + 1):
            for engine in order:
                sample = workers[engine][1](tokens)
                print(json.dumps({"sample": label, "engine": engine, "pair_index": i,
                                  "warmup": i == 0, **sample}), flush=True)
                if i:
                    samples[engine].append(sample)
        memory = {engine: workers[engine][3]() for engine in arms}
    rows = []
    for engine in arms:
        load, _, log, _ = workers[engine]
        source = [line for line in log.read_text().splitlines()
                  if line.startswith("vision projector: hash skipped (operator trust);")]
        if engine == "rust" and len(source) != 1:
            raise RuntimeError(f"missing operator-trust identity in {log}")
        raw_ms = [row["ms"] for row in samples[engine]]
        row = {"image": rgb.stem, "image_sha256": sha(rgb), "size": [w, h], "tokens": tokens,
               "engine": engine, "projector_stat": source[0] if source else None, "threads": threads,
               "cores": cores, "load_ms": load, "raw_ms": raw_ms, "samples": samples[engine],
               "resident_kib": memory[engine],
               **summary(raw_ms)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def matched(args):
    rows = []
    for name, w, h, lo, hi, tokens in (("a", 397, 277, 64, 96, 88),
                                       ("b", 397, 277, 64, 96, 88),
                                       ("large", 1024, 1024, 1024, 1024, 1024)):
        if name in args.images:
            for threads in (t for t in args.threads if t in (1, 6)):
                rows.extend(pair(args, args.fixtures / f"{name}.rgb", w, h, lo, hi, tokens, threads))
    return rows


def physical_cores(cores):
    return {Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            .read_text().strip() for cpu in cores}


def cpu_list(value):
    cores = [int(part) for part in value.split(",")]
    if not cores or any(x < 0 for x in cores) or len(cores) != len(set(cores)):
        raise argparse.ArgumentTypeError("expected distinct nonnegative CPU IDs")
    return cores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("scaling", "isolation", "matched"))
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--projector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fixtures", type=Path, help="directory containing a.rgb, b.rgb and large.rgb")
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--tokens", type=int, choices=CELLS)
    parser.add_argument("--cores", type=cpu_list, default=list(range(24, 30)))
    parser.add_argument("--decode-cores", type=cpu_list, default=[2])
    parser.add_argument("--cells", type=cpu_list, default=list(CELLS))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--threads", type=cpu_list, default=[6, 3, 1])
    parser.add_argument("--images", nargs="+", choices=("a", "b", "large"), default=["a", "b", "large"])
    args = parser.parse_args()
    vision_physical = physical_cores(args.cores)
    if len(args.cores) != len(vision_physical) or vision_physical & physical_cores(args.decode_cores):
        parser.error("vision needs distinct physical cores disjoint from decode (including SMT)")
    if args.kind == "isolation" and (not args.eval or not args.pack or not args.tokens):
        parser.error("isolation requires --eval, --pack and --tokens")
    if args.kind != "isolation" and (len(args.cores) != 6 or not args.reference or not args.fixtures):
        parser.error("paired vision trials require six cores, --reference and --fixtures")
    if args.repeats < 1 or not set(args.cells) <= set(CELLS) or not set(args.threads) <= {1, 3, 6}:
        parser.error("invalid repeats, scaling cells or thread counts")
    if args.kind == "matched" and not (set(args.threads) & {1, 6}):
        parser.error("matched requires a 1- or 6-thread arm")
    args.leases = tuple(int(os.environ[name]) for name in ("DAFLASH_LEASE_FD", "GLOBAL_VISION_LEASE_FD") if name in os.environ)
    for fd in args.leases:
        os.fstat(fd)
    start = {"loadavg": os.getloadavg(), "vision_cores": args.cores, "decode_cores": args.decode_cores,
             "binaries": {str(p): sha(p) for p in (args.runner, args.eval, args.reference) if p}}
    print(json.dumps(start), flush=True)
    result = {"scaling": scaling, "isolation": isolation, "matched": matched}[args.kind](args)
    with args.output.open("x") as out:
        json.dump({"start": start, "result": result}, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
