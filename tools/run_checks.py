#!/usr/bin/env python3
"""Run the CPU check suites from the repository root."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITES = {
    "root": ["tests"],
    "steane": ["steane_code_cultivation/tests"],
    "decoder": ["decoder_soft_output_filter/tests"],
    "magna": ["magna_accel/tests"],
    "switching": ["switching/tests"],
    "code_level": ["verification/code_level/tests"],
    "circuit_level": ["verification/circuit_level/tests"],
    "circuit_figures": ["verification/circuit_figures/tests"],
    "route2": ["route2production_gpu/tests", "route2production_gpu/campaign/tests"],
}


def run(label: str, cmd: list[str]) -> bool:
    print(f"\n== {label} ==\n$ {' '.join(cmd)}", flush=True)
    start = time.monotonic()
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    print(f"-- {label}: {'PASS' if rc == 0 else 'FAIL'} ({time.monotonic() - start:.1f} s)", flush=True)
    return rc == 0


def pytest(paths: list[str]) -> list[str]:
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *paths]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                    help="run the root checks and the data anchors")
    ap.add_argument("--only", action="append", choices=sorted(SUITES), metavar="NAME",
                    help="run one named CPU suite (repeatable)")
    ap.add_argument("--list", action="store_true", help="list the CPU suites and exit")
    args = ap.parse_args(argv)

    if args.list:
        for name, paths in SUITES.items():
            print(f"{name:16s} {' '.join(paths)}")
        return 0
    if args.quick and args.only:
        ap.error("--quick and --only are mutually exclusive")

    jobs: list[tuple[str, list[str]]] = []
    if args.quick:
        jobs = [
            ("root", pytest(["tests"])),
            ("data anchors", [sys.executable, "data/route2/verify_curated.py"]),
        ]
    else:
        names = args.only or list(SUITES)
        jobs = [(name, pytest(SUITES[name])) for name in names]

    failed = [label for label, cmd in jobs if not run(label, cmd)]
    print("\n== summary ==")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print(f"ALL PASS ({len(jobs)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
