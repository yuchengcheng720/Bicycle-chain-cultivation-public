#!/bin/bash
# Regenerate the connectivity outputs into a new directory and assert the recorded key numbers:
#   1. bc7_layout.txt   L1 cell spans of every CX class under the natural BC(5,7) placement,
#   2. tree_eval.json   schedule-level comparison: current tree (ref) vs nearest-neighbor trees
#                       (G1 comb:col:2:3, G2 comb:col:0:3:king),
#   3. geometry.json, layout.json   supporting layout quantities (same placement family),
#   4. assert_key_numbers.py   reads out/variants/key_numbers.json (reference copy; the variant
#      run is not repeated here) and asserts the recorded acceptance / error numbers,
#   5. build_key_numbers.py    cross-checks that json's reference column against ../dcheck_deltas.
# The variant columns themselves are recomputed by variant_budget.py (hours; see the README).
# Usage:  PY=<python interpreter> bash run_all.sh <new output directory>
#   (numpy needed; run from anywhere). Steps 1-3 write into the given directory and refuse to
#   overwrite; the shipped references in out/ are only read. Compare afterwards with
#   diff <dir>/bc7_layout.txt out/bc7_layout.txt, and likewise for the three json files.
set -eu
if [ $# -ne 1 ]; then
    echo "usage: PY=<python> bash run_all.sh <new output directory>" >&2
    exit 2
fi
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
OUT=$1
mkdir -p "$OUT"

"$PY" -I "$D/bc7_layout.py" "$OUT/bc7_layout.txt"
"$PY" -I "$D/tree_eval.py" "$OUT/tree_eval.json" ref comb:col:2:3 comb:col:0:3:king
"$PY" "$D/geometry.py" "$OUT/geometry.json"
"$PY" "$D/layout.py" "$OUT/layout.json"
"$PY" "$D/assert_key_numbers.py"
"$PY" -I "$D/build_key_numbers.py" --rtol 0
echo ALLDONE
