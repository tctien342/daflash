#!/usr/bin/env python3
"""Print the smallest test-ladder rung that covers the paths this branch changed.

Mapping only, no evidence: `src/<dir>/<file>.rs` becomes the Rust module path
that `cargo test --offline --locked --lib <filter>` selects, using the `mod`
declarations in `src/lib.rs`. A path the lib target cannot reach, or a
manifest/build file, selects the full suite. T1 and T2 are printed, never run.
"""
import argparse
import os
import re
import subprocess
import sys

CRATE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Any of these selects every lib test: the crate root, the dependency graph and
# the build script change what all modules compile against.
FULL_SUITE = ("src/lib.rs", "Cargo.toml", "Cargo.lock", "build.rs")

# T1 covers operator, SIMD and dtype code: the kernels module and any `simd` or
# `kernel` file, such as src/cpu/gdn/simd.rs.
KERNEL_TOKENS = {"kernel", "kernels", "simd"}

# T2 replays only these layer kinds (the rung is printed, not run).
LAYER_KINDS = ("gdn", "qsa", "moe", "hc", "ple", "head")

CARGO = ("cargo", "test", "--offline", "--locked")
ALL_PYTHON = ("python3", "-B", "-m", "unittest", "discover", "-s", "tools", "-p", "test_*.py")


def lib_modules_text(text):
    """Top-level module names `src/lib.rs` declares, including its inline and pathed modules."""
    return set(re.findall(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*[;{]", text, re.MULTILINE))


def lib_modules(root):
    """Top-level module names the lib crate root declares."""
    with open(os.path.join(root, "src", "lib.rs"), encoding="utf-8") as source:
        return lib_modules_text(source.read())


def rust_module(path, modules):
    """Rust module path for a source file, or None when the lib target cannot reach it."""
    parts = path.split("/")
    if len(parts) < 2 or parts[0] != "src":
        return None
    rest = parts[1:]
    if len(rest) == 1:
        stem = rest[0].removesuffix(".rs")
        return stem if stem in modules else None
    if rest[0] not in modules:
        return None
    # A file directly in the module directory selects its own module; anything
    # deeper selects that directory's module (src/wire/** selects wire).
    if len(rest) == 2 and rest[1] != "mod.rs":
        return f"{rest[0]}::{rest[1].removesuffix('.rs')}"
    return rest[0]


def _is_prefix(prefix, path):
    return path.split("::")[: len(prefix.split("::"))] == prefix.split("::")


def collapse(filters):
    """Smallest set of distinct prefixes: `cpu` covers `cpu::moe`."""
    unique = sorted(set(filters))
    return [f for f in unique if not any(g != f and _is_prefix(g, f) for g in unique)]


def is_kernel(path):
    """Operator, SIMD or dtype code, which needs a T1 replay of stored operands."""
    return bool(KERNEL_TOKENS & {part.removesuffix(".rs") for part in path.split("/")})


def t2_kinds(path):
    """Layer kinds a T2 slice must cover for this path; empty when T2 is not needed."""
    parts = path.split("/")
    if len(parts) < 3 or parts[1] != "cpu":
        return ()
    stem = parts[-1].removesuffix(".rs")
    if stem == "tests" or stem.endswith("_tests"):
        return ()
    for name in (parts[2].removesuffix(".rs"), stem):
        for kind in LAYER_KINDS:
            if name.startswith(kind):
                return (kind,)
    return LAYER_KINDS


def classify(paths, modules):
    """Rungs covering these paths. Pure: no git, no filesystem writes."""
    plan = {"full_suite": False, "cargo_filters": [], "python_tests": [],
            "python_all": False, "sim": False, "t1": False, "t2": []}
    for path in paths:
        if path in FULL_SUITE:
            plan["full_suite"] = True
        elif path.startswith("tools/"):
            rest = path[len("tools/"):]
            if "/" not in rest and rest.startswith("test_") and rest.endswith(".py"):
                plan["python_tests"].append(rest)
            else:
                plan["python_all"] = True
        elif path.startswith("sim/"):
            plan["sim"] = True
        elif path.startswith("src/") and path.endswith(".md"):
            continue  # source READMEs are documentation
        elif path.startswith("src/"):
            module = rust_module(path, modules)
            if module is None:
                plan["full_suite"] = True
            else:
                plan["cargo_filters"].append(module)
                plan["t1"] |= is_kernel(path)
                plan["t2"].extend(t2_kinds(path))
    plan["cargo_filters"] = collapse(plan["cargo_filters"])
    plan["t2"] = sorted(set(plan["t2"]))
    return plan


def commands(plan, root=CRATE_ROOT):
    """T0 commands to run, cheapest covering rung first; nothing from T1 or above."""
    cargo_env = dict(os.environ, CARGO_BUILD_JOBS="4")
    runnable = []
    if plan["full_suite"]:
        runnable.append((CARGO, root, cargo_env))
    else:
        runnable.extend((CARGO + ("--lib", module), root, cargo_env) for module in plan["cargo_filters"])
    if plan["python_all"]:
        runnable.append((ALL_PYTHON, root, None))
    else:
        runnable.extend((("python3", "-B", "tools/" + test), root, None)
                        for test in plan["python_tests"])
    if plan["sim"]:
        runnable.append((CARGO + ("--manifest-path", "sim/Cargo.toml"), root, cargo_env))
    return runnable


def render(plan, base):
    """Short plan; the rungs above T0 are named but never run here."""
    lines = [f"base {base}"]
    if plan["full_suite"]:
        lines.append("T0 cargo: full suite")
    elif plan["cargo_filters"]:
        lines.append("T0 cargo: " + ", ".join(plan["cargo_filters"]))
    if plan["python_all"]:
        lines.append("T0 python: all tools tests")
    elif plan["python_tests"]:
        lines.append("T0 python: " + ", ".join(test.removesuffix(".py") for test in plan["python_tests"]))
    if plan["sim"]:
        lines.append("T0 sim: simulator tests")
    if not (plan["full_suite"] or plan["cargo_filters"] or plan["python_all"]
            or plan["python_tests"] or plan["sim"]):
        lines.append("no tests")
        return lines
    lines.append("T1: operator replay (kernel, SIMD or dtype)" if plan["t1"] else "T1: not needed")
    lines.append("T2: " + (", ".join(plan["t2"]) if plan["t2"] else "not needed"))
    lines.append("T3: 16-token short model before handing the candidate to the owner")
    lines.append("T4: once per milestone, on the integration candidate")
    return lines


def git_output(root, *args):
    result = subprocess.run(("git",) + args, cwd=root, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.split()


def default_base(root):
    """Merge-base with the integration branch: what this branch adds, not its surroundings."""
    result = subprocess.run(("git", "merge-base", "gm/integration", "HEAD"), cwd=root,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0 or not result.stdout.strip():
        raise SystemExit("no merge-base with gm/integration; pass --base <rev>")
    return result.stdout.strip()


def changed_paths(root, base):
    """Committed on the branch, working tree and untracked files, each path once."""
    paths = git_output(root, "diff", "--name-only", f"{base}...HEAD")
    paths += git_output(root, "diff", "--name-only", "HEAD")
    paths += git_output(root, "ls-files", "--others", "--exclude-standard")
    return sorted(set(paths))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="compare against this revision (default: merge-base with gm/integration)")
    parser.add_argument("--run", action="store_true", help="run the T0 commands, stopping at the first failure")
    args = parser.parse_args(argv)

    root = CRATE_ROOT
    base = args.base or default_base(root)
    plan = classify(changed_paths(root, base), lib_modules(root))
    for line in render(plan, base):
        print(line)
    if not args.run:
        return 0
    for command, cwd, env in commands(plan, root):
        print("+ " + " ".join(command), flush=True)
        code = subprocess.run(command, cwd=cwd, env=env).returncode
        if code:
            print(f"failed: {' '.join(command)}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
