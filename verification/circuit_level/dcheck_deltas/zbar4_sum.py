"""dZbar weight 4 summary: read the per-ring files <parts>/ring*.json written by zbar4.py,
extrapolate to the 10 rings by ring symmetry (the zbar123b convention: x 10 / rings computed),
combine with the weight-1..3 terms, and estimate weight 5 from the geometric ratios.

    python -I zbar4_sum.py --parts <dir with ring*.json> --lower <json> [--out <json>]

--lower is either a zbar123b.py full-circuit result (fields total.delta_by_weight and A0) or a
run_deltas.py summary (fields stages.zbar_full.delta_by_weight and stages.zbar_full.A0), so the
shipped references out/CATM3_Z/summary.json + out/CATM3_Z/zbar4_full_parts/ring0.json give the
paper's numbers without any recomputation: weight 4 = ring-0 contrib x 10 / A0 = 3.8e-12, the
wrong-input total dZbar = 5.3e-10 (weights 1..4).

Extrapolation basis: zbar123b's 10 per-ring weight-2 masses are identical (relative difference 0)
and its weight-3 masses agree to 1e-4 (the per_ring entries of its full-circuit result, written by
the full run_deltas.py run). The weight-5 estimate is w4 * r with r = max(w3/w2, w4/w3)
(conservative).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def lower_terms(doc: dict) -> tuple[dict, float]:
    """(delta_by_weight w1..w3, A0) from a zbar123b result or a run_deltas summary."""
    if "stages" in doc:
        z = doc["stages"]["zbar_full"]
        return dict(z["delta_by_weight"]), z["A0"]
    return dict(doc["total"]["delta_by_weight"]), doc["A0"]


def summarize(parts: Path, lower: dict) -> dict:
    files = sorted(parts.glob("ring*.json"))
    assert files, f"no ring*.json in {parts}"
    recs = [json.loads(p.read_text()) for p in files]
    w, A0 = lower_terms(lower)
    contrib = sum(r["contrib"] for r in recs) * 10 / len(recs)
    w["w4"] = contrib / A0
    r23 = w["w3"] / w["w2"] if w["w2"] else 0.0
    r34 = w["w4"] / w["w3"] if w["w3"] else 0.0
    rr = max(r23, r34)
    gates = [dict(ring=r["ring"], n_mismatch=r["gate"]["n_mismatch"], n_brute_pos=r["gate"]["n_brute_pos"])
             for r in recs if r.get("gate")]
    return dict(A0=A0, rings_done=[r["ring"] for r in recs], extrapolated=len(recs) < 10, delta_by_weight=w,
                delta_w1_w4=sum(w.values()), ratio_w3_w2=r23, ratio_w4_w3=r34, w5_estimate=w["w4"] * rr,
                M4_cond_by_ring={str(r["ring"]): r["M4_cond"] for r in recs},
                M4_by_type_ring0=next((r["M_cond"] for r in recs if r["ring"] == 0), None),
                check_w23_ring0=next((r["check_w23"] for r in recs if r["ring"] == 0), None),
                gates=gates, part_md5={p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in files})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--lower", required=True, help="zbar123b full-circuit json or run_deltas summary.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = summarize(Path(a.parts), json.loads(Path(a.lower).read_text()))
    w = res["delta_by_weight"]
    print(json.dumps({k: res[k] for k in ("rings_done", "delta_by_weight", "delta_w1_w4", "ratio_w3_w2",
                                          "ratio_w4_w3", "w5_estimate", "gates")}))
    print(f"dZbar w4 = {w['w4']:.3e} (ring{'s' if len(res['rings_done']) > 1 else ''} "
          f"{res['rings_done']} x 10/{len(res['rings_done'])}); dZbar w1..w4 = {res['delta_w1_w4']:.3e}")
    if a.out:
        out = Path(a.out)
        assert not out.exists(), f"{out} already exists, refusing to overwrite"
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
