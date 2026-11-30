#!/usr/bin/env python3
"""Read-only Engineering Studio installation diagnostics; no CA or IOC access."""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODULES = ("ecmc", "ecmccfg", "ecmccomp", "ecmc_cfg_tool", "ecmc_podman")
PACKAGES = {"numpy": "numpy", "yaml": "PyYAML", "jinja2": "Jinja2", "epics": "pyepics"}


def git(root, *args):
    try:
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                           text=True, timeout=5)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def dependency(module, distribution):
    try:
        found = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        found = False
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"available": found, "version": version}


def submodules(root):
    result = {}
    for name in MODULES:
        expected = git(root, "rev-parse", "HEAD:"+name)
        directory = root/name
        # An empty submodule directory can resolve to the parent checkout.
        actual = git(directory, "rev-parse", "HEAD") if (directory/".git").exists() else None
        result[name] = {"expected": expected, "actual": actual,
                        "status": "missing" if actual is None else
                        "matched" if expected == actual else "different"}
    return result


def port_available(port, kind):
    try:
        with socket.socket(socket.AF_INET, kind) as sock:
            sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def inspect(root=ROOT, simulation=False):
    root = Path(root).resolve()
    qt = {name: dependency(name, name) for name in ("PyQt5", "PySide6")}
    packages = {name: dependency(name, dist) for name, dist in PACKAGES.items()}
    modules = submodules(root)
    tools = {name: shutil.which(name) for name in ("git", "bash", "podman", "caget", "caput", "caQtDM")}
    result = {
        "schema": 1, "platform": platform.system(), "architecture": platform.machine(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "studio_commit": git(root, "rev-parse", "HEAD"),
        "submodules": modules, "qt": qt, "packages": packages, "tools": tools,
        "errors": [], "warnings": [],
    }
    errors, warnings = result["errors"], result["warnings"]
    if sys.version_info < (3, 9):
        errors.append("Python 3.9 or newer required")
    if platform.system() not in ("Darwin", "Linux"):
        errors.append("Unsupported host platform")
    if not any(v["available"] for v in qt.values()):
        errors.append("No supported Qt binding")
    for name in ("numpy", "yaml", "jinja2"):
        if not packages[name]["available"]:
            errors.append("Missing Python module: "+name)
    if not packages["epics"]["available"]:
        warnings.append("PyEpics missing; native online tools and mechanical simulation need it")
    for name, item in modules.items():
        if item["status"] == "missing":
            errors.append("Submodule missing: "+name)
        elif item["status"] != "matched":
            warnings.append("Submodule differs from pinned commit: "+name)
    if simulation:
        result["simulation"] = {"tcp_5064_available": port_available(5064, socket.SOCK_STREAM),
                                "udp_5064_available": port_available(5064, socket.SOCK_DGRAM)}
        if not tools["podman"]:
            errors.append("Podman not found")
        if not packages["epics"]["available"]:
            errors.append("PyEpics required for host simulation tools")
        if not all(result["simulation"].values()):
            errors.append("Local CA port 5064 occupied; stop conflicting simulation before launch")
    result["status"] = "failed" if errors else "ready"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--simulation", action="store_true",
                        help="Also check Podman executable and local CA port availability")
    args = parser.parse_args(argv)
    report = inspect(simulation=args.simulation)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("Engineering Studio:", report["status"])
        print("Python:", report["python"]["version"], report["python"]["executable"])
        print("Revision:", report["studio_commit"] or "unknown")
        for name, item in report["submodules"].items():
            print(" ", name, item["status"], item["actual"] or "")
        for message in report["errors"]:
            print("ERROR:", message)
        for message in report["warnings"]:
            print("WARNING:", message)
        if args.simulation:
            print("CA ports:", report["simulation"])
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
