"""Rebuild the rows of out/variants/key_numbers.json from result files and compare them with the
shipped json (the variant columns G1 / G2 and the current-tree reference column side by side).

Column sources:
  ref  --ref-deltas <dir> (default ../dcheck_deltas/out/CATM3_Z): a run_deltas.py result, i.e.
       summary.json (stages.acc_r7.le3, w2_full, w3_full, w4_chk, w4_full, zbar_chk_r0, zbar_full)
       plus zbar4_full_parts/ring0.json; or --ref-work <dir>: a variant_budget.py result for
       --spec ref (same layout as the variant columns);
  G1   <work>/comb_col_2_3, G2 <work>/comb_col_0_3_king: variant_budget.py results (summary.json of
       verify_tree.py plus res/w4_chk.json, w4_full.json, zbar123b_chk_r0.json, zbar123b_full.json,
       zbar4_full_parts/ring0.json).

    python -I build_key_numbers.py [--work <variant_budget work dir>] [--cols ref,G1,G2]
        [--ref-deltas <dir> | --ref-work <dir>] [--check <json>] [--rtol 1e-9] [--out <json>]

--check (default out/variants/key_numbers.json) compares every rebuilt value of the selected
columns with the shipped one: integers, strings and dicts exactly, floats to --rtol (the shipped
variant columns come from a run on another platform, where the le3 floats differ in the last
digits; rtol 0 demands bitwise equality). Exit 1 on any difference. With the default --cols ref
nothing is recomputed: it cross-checks the shipped reference column against the shipped
../dcheck_deltas references.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLS = {"ref": None, "G1": "comb_col_2_3", "G2": "comb_col_0_3_king"}


def jl(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def from_variant(d: Path) -> dict:
    """Normalized record of a variant_budget.py spec directory."""
    s, r = jl(d / "summary.json"), d / "res"
    w4c, w4f = jl(r / "w4_chk.json"), jl(r / "w4_full.json")
    zc, zf = jl(r / "zbar123b_chk_r0.json"), jl(r / "zbar123b_full.json")
    st = s["stages"]
    return dict(le3=st["le3"]["acceptance"], w2_full=st["w2_full"], w3_full=st["w3_full"],
                w4_chk_delta4=w4c["delta4"], w4_full_delta4=w4f["delta4"], w4_full_n=w4f["w4_n_malignant"],
                w4_full_E4=w4f["E4"], zc_delta=zc["total"]["delta"], zf_delta=zf["total"]["delta"],
                zf_by_weight=zf["total"]["delta_by_weight"], zf_gate2=zf["gate2"], zf_gate3=zf["gate3"],
                z4=jl(r / "zbar4_full_parts" / "ring0.json"))


def from_deltas(d: Path) -> dict:
    """Normalized record of a run_deltas.py result (summary.json + zbar4_full_parts/ring0.json)."""
    st = jl(d / "summary.json")["stages"]
    return dict(le3=st["acc_r7"]["le3"]["acceptance"], w2_full=st["w2_full"], w3_full=st["w3_full"],
                w4_chk_delta4=st["w4_chk"]["delta4"], w4_full_delta4=st["w4_full"]["delta4"],
                w4_full_n=st["w4_full"]["n_malignant"], w4_full_E4=st["w4_full"]["E4"],
                zc_delta=st["zbar_chk_r0"]["delta"], zf_delta=st["zbar_full"]["delta"],
                zf_by_weight=st["zbar_full"]["delta_by_weight"], zf_gate2=st["zbar_full"]["gate2"],
                zf_gate3=st["zbar_full"]["gate3"], z4=jl(d / "zbar4_full_parts" / "ring0.json"))


def gate_mismatch(d) -> dict:
    """The mismatch counts of the zbar123b full-circuit gates 2 and 3 (ring 0 only, by the parameters)."""
    return {f"gate{g[-1]}.{ring}.{k}": v for g in ("zf_gate2", "zf_gate3") for ring, rec in d[g].items()
            for k, v in rec.items() if "mismatch" in k}


# row name (as in the shipped json) -> value from a normalized record
ROWS = {
    "le3 acceptance (rounds13=7, 1e6 shots, seed 11)": lambda d: d["le3"],
    "full-circuit weight-1 malignant count": lambda d: d["w2_full"]["w1_malignant"],
    "full-circuit weight-2 malignant count": lambda d: d["w2_full"]["w2_malignant"],
    "full-circuit weight-3 malignant count": lambda d: d["w3_full"]["w3_malignant"],
    "full-circuit weight-3 malignant steps": lambda d: d["w3_full"]["hit_steps"],
    "full-circuit delta3": lambda d: d["w3_full"]["delta3_1mF"],
    "check-segment delta4": lambda d: d["w4_chk_delta4"],
    "full-circuit delta4": lambda d: d["w4_full_delta4"],
    "full-circuit weight-4 malignant count": lambda d: d["w4_full_n"],
    "full-circuit E4": lambda d: d["w4_full_E4"],
    "check-segment Zbar weights 1-3 (ring 0 only; total.delta already extrapolated x10)": lambda d: d["zc_delta"],
    "full-circuit Zbar weights 1-3 (10 rings)": lambda d: d["zf_delta"],
    "  of which weight 1": lambda d: d["zf_by_weight"]["w1"],
    "  of which weight 2": lambda d: d["zf_by_weight"]["w2"],
    "  of which weight 3": lambda d: d["zf_by_weight"]["w3"],
    "full-circuit Zbar weight 4: ring-0 M4_cond (not extrapolated)": lambda d: d["z4"]["M4_cond"],
    "  same, contrib (M4_cond x w_z, not extrapolated)": lambda d: d["z4"]["contrib"],
    "  M4_cond x10 (extrapolated to 10 rings by ring symmetry)": lambda d: d["z4"]["M4_cond"] * 10,
    "zbar4 gate: coarse-vs-exhaustive mismatch count (must be 0)": lambda d: d["z4"]["gate"]["n_mismatch"],
    "zbar123b full-circuit gate 2/3 mismatch counts (all must be 0)": gate_mismatch,
}


def same(a, b, rtol: float) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        return a == b or (rtol > 0 and math.isclose(a, b, rel_tol=rtol, abs_tol=0.0))
    return type(a) is type(b) and a == b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", help="variant_budget.py work directory (columns G1, G2)")
    ap.add_argument("--cols", default="ref", help="comma-separated subset of ref,G1,G2 (default ref)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ref-deltas", default=str(HERE.parent / "dcheck_deltas" / "out" / "CATM3_Z"))
    g.add_argument("--ref-work", help="variant_budget.py result directory of --spec ref")
    ap.add_argument("--check", default=str(HERE / "out" / "variants" / "key_numbers.json"))
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--out", help="also write the rebuilt rows as json (refuses to overwrite)")
    a = ap.parse_args()
    cols = a.cols.split(",")
    assert set(cols) <= set(COLS), cols
    data = {}
    for c in cols:
        if c == "ref":
            data[c] = from_variant(Path(a.ref_work)) if a.ref_work else from_deltas(Path(a.ref_deltas))
        else:
            assert a.work, f"column {c} needs --work"
            data[c] = from_variant(Path(a.work) / COLS[c])
    rows = {name: {c: get(d) for c, d in data.items()} for name, get in ROWS.items()}
    shipped = {r["name"]: r["values"] for r in jl(a.check)["rows"]}
    assert set(shipped) == set(rows), sorted(set(shipped) ^ set(rows))
    bad, worst = [], 0.0
    for name, vals in rows.items():
        for c, v in vals.items():
            w = shipped[name][c]
            if isinstance(v, float) and isinstance(w, float) and v != w:
                worst = max(worst, abs(v / w - 1) if w else math.inf)
            if not same(v, w, a.rtol):
                bad.append((name, c, v, w))
    for name, vals in rows.items():
        print(f"{name:85s} " + "  ".join(f"{c}={v}" for c, v in vals.items()))
    if a.out:
        out = Path(a.out)
        assert not out.exists(), f"{out} already exists, refusing to overwrite"
        out.write_text(json.dumps(dict(columns=cols, rows=rows), indent=1), encoding="utf-8")
    print(f"compared {len(rows)} rows x {len(cols)} columns with {Path(a.check).name}: "
          f"{len(bad)} differences (rtol {a.rtol:g}; largest float deviation {worst:.3g})")
    for b in bad:
        print("  DIFF", *b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
