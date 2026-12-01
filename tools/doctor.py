"""Check the local development tools. No installs, network or server probes."""
import platform
import shutil
import subprocess
import sys


def main():
    print(f"{platform.system()} {platform.machine()} / Python {platform.python_version()}")
    ok = sys.version_info >= (3, 10)
    for args in (["git", "--version"], ["ssh", "-V"], ["rustc", "--version"],
                 ["cargo", "--version"], ["rustfmt", "--version"], ["cargo", "clippy", "--version"]):
        if not shutil.which(args[0]):
            print(f"missing: {args[0]}")
            ok = False
            continue
        probe = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(probe.stdout.strip())
        ok &= probe.returncode == 0
        if args[0] == "rustc" and probe.returncode == 0:
            major, minor = probe.stdout.split()[1].split(".")[:2]
            if (int(major), int(minor)) < (1, 85):
                print("sim requires Rust 1.85+ (edition 2024)")
                ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
