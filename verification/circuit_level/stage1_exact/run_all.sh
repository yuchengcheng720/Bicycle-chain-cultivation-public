#!/bin/bash
# Regenerate the stage1_exact references in out/:
#   1. circuit snapshots for the three d=3 checks (double / zflag / single2, gen schedule),
#   2. the six weight<=2 exact enumerations (true T and S surrogate, uniform noise),
#   3. the summary with the X-hook grouping of the double check,
#   4. the weight<=3 exact run on the zflag+compact circuit (with its brute3 cross-check
#      and the hit-triple classification).
#   The brute3 cross-check covers 8 single faults (4 taken from the hit triples, 4 drawn at
#   random with seed 11) and every legal triple containing each of them (20,511,972 triples).
# Usage:  PY=<python interpreter with magna installed> bash run_all.sh
# The scripts write into out/ next to themselves and refuse to overwrite, and the shipped
# references live in that out/; so run a copy of this directory placed next to it (the scripts
# locate the repository root by depth):
#   cd verification/circuit_level
#   cp -r stage1_exact stage1_exact_rerun && rm -r stage1_exact_rerun/out
#   PY=python bash stage1_exact_rerun/run_all.sh
# and compare stage1_exact_rerun/out/*.json with stage1_exact/out/*.json (see the README).
set -eu
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}

mkdir -p "$D/out/mg"
cd "$D/out"
"$PY" "$D/gen_variants.py" --out circ

# The double true-T enumeration normalizes by the sampled acceptance of the same circuit:
# 0.688365 = 137,673 kept of 200,000 shots (clifft exact-T sampling of the double/gen/uniform
# circuit at p = 1e-3 with full postselection, seed 20261019; the README gives the commands).
# Leaving --a0 off would use the first-order acceptance (0.68001) and read dF_w2 = 3.744e-7
# instead of 3.70e-7.
"$PY" -I "$D/enum_exact.py" --circ circ/double_uniform_T.txt \
    --meta circ/double_uniform.meta.json --workdir mg \
    --out enum_double_uniform_T.json --a0 0.688365
for spec in zflag_uniform_T.txt single2_uniform_T.txt double_uniform_S.stim zflag_uniform_S.stim single2_uniform_S.stim; do
    tag=${spec%_*}; m=${spec##*_}; m=${m%%.*}
    "$PY" -I "$D/enum_exact.py" --circ circ/$spec --meta circ/$tag.meta.json \
        --workdir mg --out enum_${tag}_$m.json
done
"$PY" -I "$D/summarize.py" enum_*.json

# Weight<=3 exact on the zflag + compact circuit and its cross-checks.
"$PY" "$D/gen.py" circ
"$PY" "$D/w3.py" --magna circ/zflag_compact_T.magna --tag zflag_compact --workers 8
"$PY" "$D/brute3.py" zflag_compact circ/zflag_compact_T.magna
"$PY" "$D/analyze.py"
echo ALLDONE
