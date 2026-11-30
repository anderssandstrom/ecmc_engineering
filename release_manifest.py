#!/usr/bin/env python3
"""Capture a tested checkout and Python environment, without building or installing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from engineering_doctor import inspect, git, ROOT


def capture(root=ROOT):
    report = inspect(root=root)
    if report["errors"] or any(v["status"] != "matched" for v in report["submodules"].values()):
        raise RuntimeError("Release capture requires a healthy, pinned checkout")
    dirty = git(root, "status", "--porcelain", "--untracked-files=normal")
    if dirty is None or dirty:
        raise RuntimeError("Release capture requires a clean checkout")
    for name in report["submodules"]:
        dirty = git(Path(root)/name, "status", "--porcelain", "--untracked-files=normal")
        if dirty is None or dirty:
            raise RuntimeError("Dirty submodule: "+name)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"],
                            text=True, capture_output=True, check=True, timeout=30)
    report["python_lock"] = sorted(line for line in freeze.stdout.splitlines() if line.strip())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = capture()
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print("Release capture:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
