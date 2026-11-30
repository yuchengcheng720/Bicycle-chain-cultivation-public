# -*- coding: utf-8 -*-
"""Anchor recomputation for the curated route-2 package: rebuild every curve from the
sufficient statistics (dual-confidence histograms + retained hard-sample rows) and check
the anchors. Usage: python3 verify_curated.py (needs numpy).
Exit code 0 when all checks PASS."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LO, HI, STEP = -48.0, 96.0, 1 / 64
NB = int(round((HI - LO) / STEP)) + 2
TWOL = 10
Z95 = 1.959963984540054

ANCHORS = {
    "m1n_weighted": {"bin": 3272, "tau": 3.109375, "fail_count": 10.75,
                     "n_keep": 1380548643, "err": 7.786759310877827e-09},
    "m1n_unweighted": {"bin": 3291, "tau": 3.40625, "cnt": 10,
                       "n_keep": 1380291102, "P_block": 7.244848558039896e-09},
    "pooled_K25": {"bin": 3291, "tau": 3.40625, "cnt": 25,
                   "n_keep": 2760705923, "P_block": 9.055654856868288e-09,
                   "one_minus_F": 1.448904777098926e-09},
    "pooled_K20": {"bin": 3531, "tau": 7.15625, "cnt": 20,
                   "n_keep": 2750341821, "P_block": 7.271823395656391e-09},
    "pooled_K10": {"bin": 4012, "tau": 14.671875, "cnt": 10,
                   "n_keep": 2709281626, "P_block": 3.6910153245176144e-09,
                   "one_minus_F": 5.905624519228183e-10},
}
TOTALS = {"m0r": {"shots": 25000345600, "acc": 1393018351, "cap": 8660, "rows": 11505},
          "m1n": {"shots": 24999654400, "acc": 1392895738, "cap": 8772, "rows": 11625}}
POOLED_NOFILTER = {"P_block": 8.302481433769726e-06, "one_minus_F": 3.852110889698006e-06}

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


def hist_bins(values):
    n_in = NB - 2
    c = np.asarray(values, dtype=np.float64).ravel()
    out = np.zeros(c.shape, np.int64)
    fin = np.isfinite(c)
    cf = c[fin]
    t = np.clip(np.floor((cf - LO) / STEP), -1.0, float(n_in)).astype(np.int64)
    t = np.where((t >= 0) & (cf < LO + t * STEP), t - 1, t)
    t = np.where((t < n_in) & (cf >= LO + (t + 1) * STEP), t + 1, t)
    out[fin] = np.clip(t + 1, 0, n_in + 1)
    return out


def wilson(s1, n):
    p = s1 / n
    z2 = Z95 * Z95
    den = 1.0 + z2 / n
    ctr = (p + z2 / (2 * n)) / den
    half = (Z95 / den) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, ctr - half), min(1.0, ctr + half)


def load(machine):
    suf = np.load(HERE / "stats" / f"{machine}_sufficient.npz", allow_pickle=False)
    rows = np.load(HERE / "stats" / f"{machine}_retained_rows.npz", allow_pickle=False)
    return {k: suf[k] for k in suf.files}, {k: rows[k] for k in rows.files}


def curves(hist, ca, fa, rg):
    b = hist_bins(ca)
    suf_cnt = np.bincount(b, minlength=NB)[::-1].cumsum()[::-1]
    suf_fail = np.bincount(b, weights=fa, minlength=NB)[::-1].cumsum()[::-1]
    suf_ring = np.bincount(b, weights=rg.sum(axis=1), minlength=NB)[::-1].cumsum()[::-1]
    suf_hist = hist[::-1].cumsum()[::-1]
    return suf_hist, suf_cnt, suf_fail, suf_ring


m0, r0 = load("m0r")
m1, r1 = load("m1n")

# —— final account ——
for m, (s, r) in (("m0r", (m0, r0)), ("m1n", (m1, r1))):
    e = TOTALS[m]
    check(f"{m}.shots", int(s["n_shots"]) == e["shots"], f"{int(s['n_shots'])}")
    check(f"{m}.accepted", int(s["n_accepted"]) == e["acc"], f"{int(s['n_accepted'])}")
    check(f"{m}.cap_hit", int(s["n_cap_hit"]) == e["cap"], f"{int(s['n_cap_hit'])}")
    check(f"{m}.rows", int(r["rows_fail_prob"].shape[0]) == e["rows"], f"{r['rows_fail_prob'].shape[0]}")
    check(f"{m}.hist_sum==acc", int(s["hist_g_eff_aug"].sum()) == int(s["n_accepted"]))
    check(f"{m}.rows_all_accepted", bool(np.asarray(r["rows_accepted"], bool).all()))
    fp = np.asarray(r["rows_fail_prob"], np.float64)
    rg = np.asarray(r["rows_fail_prob_rings"], np.float64)
    recon = 1.0 - np.prod(1.0 - rg, axis=1)
    check(f"{m}.fail_prob==1-Pi(1-q_r)", np.allclose(fp, recon, rtol=0, atol=1e-12),
          f"max|diff|={np.max(np.abs(fp - recon)):.3e}")

check("pooled.shots==5e10", int(m0["n_shots"]) + int(m1["n_shots"]) == 50_000_000_000)
hP = m0["hist_g_eff_aug"] + m1["hist_g_eff_aug"]
check("pooled.hist_sum==acc", int(hP.sum()) == int(m0["n_accepted"]) + int(m1["n_accepted"]))
caP = np.concatenate([np.asarray(r0["rows_g_eff_aug"], np.float64), np.asarray(r1["rows_g_eff_aug"], np.float64)])
faP = np.concatenate([np.asarray(r0["rows_fail_prob"], np.float64), np.asarray(r1["rows_fail_prob"], np.float64)])
rgP = np.concatenate([np.asarray(r0["rows_fail_prob_rings"], np.float64), np.asarray(r1["rows_fail_prob_rings"], np.float64)])
sH, sC, sF, sR = curves(hP, caP, faP, rgP)
check("pooled.nofilter.P_block", abs(faP.size / (int(m0["n_accepted"]) + int(m1["n_accepted"])) - POOLED_NOFILTER["P_block"]) < 1e-18, f"{faP.size/(int(m0['n_accepted'])+int(m1['n_accepted'])):.12e}")
accP = int(m0["n_accepted"]) + int(m1["n_accepted"])
check("pooled.nofilter.1mF", abs(float(rgP.sum()) / (accP * TWOL) - POOLED_NOFILTER["one_minus_F"]) < 1e-18, f"{float(rgP.sum())/(accP*TWOL):.12e}")

# —— m1n dual-convention anchors ——
sH1, sC1, sF1, sR1 = curves(m1["hist_g_eff_aug"],
                            np.asarray(r1["rows_g_eff_aug"], np.float64),
                            np.asarray(r1["rows_fail_prob"], np.float64),
                            np.asarray(r1["rows_fail_prob_rings"], np.float64))
a = ANCHORS["m1n_weighted"]
check("m1n.weighted.bin3272", abs(float(sF1[a["bin"]]) - a["fail_count"]) < 1e-9 and int(sH1[a["bin"]]) == a["n_keep"]
      and abs(float(sF1[a["bin"]]) / int(sH1[a["bin"]]) - a["err"]) < 1e-18,
      f"fail={float(sF1[3272]):.6f} n_keep={int(sH1[3272])}")
a = ANCHORS["m1n_unweighted"]
kc = int(np.flatnonzero(sC1 >= a["cnt"])[-1])
check("m1n.unweighted.crossing", kc == a["bin"] and int(sH1[kc]) == a["n_keep"]
      and abs(a["cnt"] / int(sH1[kc]) - a["P_block"]) < 1e-18,
      f"bin={kc} n_keep={int(sH1[kc])} P_block={a['cnt']/int(sH1[kc]):.12e}")

# —— pooled K=25 / K=20 / K=10 anchors ——
for key in ("pooled_K25", "pooled_K20", "pooled_K10"):
    a = ANCHORS[key]
    kc = int(np.flatnonzero(sC >= a["cnt"])[-1])
    n_k = int(sH[kc])
    ok = (kc == a["bin"] and n_k == a["n_keep"]
          and abs(a["cnt"] / n_k - a["P_block"]) < 1e-18)
    detail = f"bin={kc} n_keep={n_k} P_block={a['cnt']/n_k:.12e}"
    if "one_minus_F" in a:
        ok = ok and abs(float(sR[kc]) / (n_k * TWOL) - a["one_minus_F"]) < 1e-18
        detail += f" 1mF={float(sR[kc])/(n_k*TWOL):.12e}"
    lo, hi = wilson(a["cnt"], n_k)
    check(key, ok, detail + f" wilson=[{lo:.6e},{hi:.6e}]")

# —— evidence-file anchors (compliance/ subset shipped with this package) ——
# identity anchors: algo_sha single-valued across both machines + package_code_sha
ALGO_SHA = "d5df9f0c1c8d2be0ffa821e190d4c92d8f7398eee0e2b392590b622b4d0cd58c"
try:
    ids = []
    for m, w in (("m0r", "w0"), ("m1n", "w30518")):
        ids.append(json.load(open(HERE / "compliance" / f"identity_{m}_{w}.json", encoding="utf-8")))
    ok = (all(i["algo"]["algo_sha"] == ALGO_SHA for i in ids)
          and all(i["algo"]["package_code_sha"].startswith("e969459b12f789c6") for i in ids)
          and ids[0]["algo"]["algo_sha"] == ids[1]["algo"]["algo_sha"])
    check("identity.algo_sha_single_value", ok,
          f"algo_sha={ids[0]['algo']['algo_sha'][:12]}… pkg={ids[0]['algo']['package_code_sha'][:16]}…")
except (OSError, KeyError):
    check("identity.algo_sha_single_value", False, "compliance/identity_*.json missing")

# —— summary ——
n_pass = sum(1 for _, ok, _ in results if ok)
for name, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
print(f"\nverdict: {'PASS' if n_pass == len(results) else 'FAIL'}  ({n_pass}/{len(results)})")
sys.exit(0 if n_pass == len(results) else 1)
