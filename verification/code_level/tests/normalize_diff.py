"""Normalize-then-compare for verification script outputs.

Usage: python -I normalize_diff.py [--float-noise A] <produced> <reference>

The shipped reference outputs record what the scripts print on a
reference run. Runs on any machine differ from them only in
wall-clock fields, so both sides are normalized before a byte compare:

  - lines added by a /usr/bin/time wrapper: "EXIT <n>", "TIME ...",
    "Maximum resident set size ..." (and the rest of the /usr/bin/time
    report), "Command exited with non-zero status <n>";
  - lines the scripts themselves print with their timings:
    "wall <t> s, maxRSS <n> KB", "peak_RSS_MB <float>";
  - inline runtimes inside check details (", 24s, " style);
  - MILP witness supports (", witness support = [7, 10, ...]"): the
    asserted value is the distance; HiGHS may return any optimal witness;
  - the JSON fields "seconds": <float> inside jsonl lines, "elapsed_s":
    <float>, "sec": <float> and "out": "<path>" inside report JSONs (the
    caller-chosen output location and the runtimes are echoed back).

With --float-noise A, a floating-point literal on an otherwise identical
line may differ only when both values are at or below A in magnitude
(round-off diagnostics such as max|lhs-rhs| ~ 1e-15, whose digits depend
on the BLAS build); every other literal must still match exactly. Without
it everything else must match byte for byte. Prints a
unified diff of the normalized texts and exits non-zero on any difference.
"""
from __future__ import annotations

import argparse
import difflib
import re
from pathlib import Path

VOLATILE_LINE = re.compile(
    r"^(EXIT \d+|TIME .*|Maximum resident|Average |Major \(|Minor \(|Voluntary |"
    r"Involuntary |Swaps: |File system |Socket m|Signals |Page size|Exit status|"
    r"wall [0-9.]+ s, maxRSS|peak_RSS_MB|peak RSS \(MB\):|Command exited with)"
)
SECONDS_FIELD = re.compile(r'"seconds":\s*[0-9.eE+-]+')
ELAPSED_FIELD = re.compile(r'"elapsed_s":\s*[0-9.eE+-]+')
SEC_FIELD = re.compile(r'"sec":\s*[0-9.eE+-]+')
OUT_FIELD = re.compile(r'"out":\s*"[^"]*"')
INLINE_SECONDS = re.compile(r", \d+(?:\.\d+)?s, ")
WITNESS = re.compile(r"witness support = \[[0-9, ]*\]")
FLOAT = re.compile(
    r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+[eE][-+]?\d+)(?:[eE][-+]?\d+)?")


def lines_equal(x: str, y: str, float_noise: float) -> bool:
    if x == y:
        return True
    xs, ys = FLOAT.findall(x), FLOAT.findall(y)
    if len(xs) != len(ys) or FLOAT.sub("<f>", x) != FLOAT.sub("<f>", y):
        return False
    return all(p == q or (abs(float(p)) <= float_noise and abs(float(q)) <= float_noise)
               for p, q in zip(xs, ys))


def normalize(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        if VOLATILE_LINE.match(line):
            continue
        line = SECONDS_FIELD.sub('"seconds": <t>', line)
        line = ELAPSED_FIELD.sub('"elapsed_s": <t>', line)
        line = SEC_FIELD.sub('"sec": <t>', line)
        line = OUT_FIELD.sub('"out": "..."', line)
        line = INLINE_SECONDS.sub(", <t>s, ", line)
        out.append(WITNESS.sub("witness support = [...]", line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("produced")
    ap.add_argument("reference")
    ap.add_argument("--float-noise", type=float, default=0.0)
    args = ap.parse_args()
    a = normalize(Path(args.produced).read_text(encoding="utf-8", errors="replace"))
    b = normalize(Path(args.reference).read_text(encoding="utf-8", errors="replace"))
    exact = a == b
    approx = (not exact and args.float_noise > 0 and len(a) == len(b)
              and all(lines_equal(x, y, args.float_noise) for x, y in zip(a, b)))
    if exact or approx:
        how = "byte-for-byte" if exact else f"round-off literals <= {args.float_noise:g} differ"
        print(f"OK    {args.produced} matches reference after normalization "
              f"({len(a)} lines, {how})")
        return 0
    diff = list(difflib.unified_diff(b, a, fromfile="reference", tofile="produced", lineterm=""))
    for line in diff[:60]:
        print(line)
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"DIFF  {len(diff)} diff lines; first mismatch at line {first}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
