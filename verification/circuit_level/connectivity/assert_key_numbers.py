"""Assert the acceptance/error numbers recorded in out/variants/key_numbers.json.

The variant columns (G1 / G2 nearest-neighbor cat trees) of that json were computed by
variant_budget.py and assembled with the current-tree reference column by build_key_numbers.py;
this loader only reads and asserts them -- it does not recompute any simulation number (the slow
test recomputes the variant columns, build_key_numbers.py cross-checks the reference column against
../dcheck_deltas/out/CATM3_Z).

The numbers of App. E.6 belong to G2 `comb:col:0:3:king`, the trees whose cat-cat gates act
only between nearest and diagonal next-nearest neighbours: cat idling 19 -> 156 qubit-steps
(tree_eval.json), retention 5.54% -> 4.84% and error contribution 7.1e-10 -> 8.2e-10. G1
`comb:col:2:3` (nearest neighbours only) is an extra variant that the paper does not quote.

Asserted values (current tree -> G2):
  - 7-round le3 acceptance 0.0554385 -> 0.0484173 (G1: 0.0438325);
  - total error delta3 + delta4 + Zbar(weights 2..4) 7.128e-10 -> 8.227e-10 (G1: 9.938e-10),
    with the Zbar weight-4 term taken as contrib x 10 / A0 (ring 0 extrapolated to 10 rings).
The full-line first-order acceptance A0 of each column is the value recorded by that run's
full-line weight-2 stage (pinned below); everything else is read from the json rows.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "out" / "variants" / "key_numbers.json"

# A0 recorded by each column's full-line weight-2 stage (stages.w2_full.A0)
A0 = {"ref": 0.00962991146941357, "G1": 0.007612232205580137, "G2": 0.008396420523360747}

ROWS = {r["name"]: r for r in json.loads(DATA.read_text(encoding="utf-8"))["rows"]}


def val(name: str, col: str):
    return ROWS[name]["values"][col]


def total(col: str) -> float:
    d3 = val("full-circuit delta3", col)
    d4 = val("full-circuit delta4", col)
    z2 = val("  of which weight 2", col)
    z3 = val("  of which weight 3", col)
    w4 = val("  same, contrib (M4_cond x w_z, not extrapolated)", col) * 10 / A0[col]
    return d3 + d4 + z2 + z3 + w4


def main() -> None:
    # gate rows: malignant counts and gate mismatch counts must be the recorded values
    assert val("full-circuit weight-1 malignant count", "ref") == 0
    assert val("full-circuit weight-2 malignant count", "ref") == 0
    for col in ("ref", "G1", "G2"):
        assert val("full-circuit weight-3 malignant count", col) == 70
        assert val("full-circuit weight-3 malignant steps", col) == {"bc7:cx2": 70}
        assert val("full-circuit weight-4 malignant count", col) == 3509317
        assert val("zbar4 gate: coarse-vs-exhaustive mismatch count (must be 0)", col) == 0
        assert all(v == 0 for v in val("zbar123b full-circuit gate 2/3 mismatch counts (all must be 0)", col).values())
    # retention: 7-round le3 acceptance, current tree -> nearest-neighbor variants
    le3 = {c: val("le3 acceptance (rounds13=7, 1e6 shots, seed 11)", c) for c in ("ref", "G1", "G2")}
    print("le3 acceptance (7 rounds, 1e6 shots, seed 11):")
    for c, v in le3.items():
        print(f"  {c:4s} {v:.6g}")
    assert f"{le3['ref']:.6g}" == "0.0554385"
    assert f"{le3['G2']:.6g}" == "0.0484173"
    assert f"{le3['G1']:.6g}" == "0.0438325"
    # error budget: delta3 + delta4 + Zbar weights 2..4
    tot = {c: total(c) for c in ("ref", "G1", "G2")}
    print("total error delta3 + delta4 + Zbar(w2..w4):")
    for c, v in tot.items():
        print(f"  {c:4s} {v:.3e}")
    assert f"{tot['ref']:.3e}" == "7.128e-10"
    assert f"{tot['G2']:.3e}" == "8.227e-10"
    assert f"{tot['G1']:.3e}" == "9.938e-10"
    print("key numbers: all assertions passed")


if __name__ == "__main__":
    main()
