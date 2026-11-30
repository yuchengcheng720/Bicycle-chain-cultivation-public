"""dZbar: the "single-ring Zbar input x circuit weight-1/2/3 faults" accepted-and-wrong mass
(p = 1e-3, uniform, magna true T, exact decision + the linear necessary-condition filter).

Built on the repository modules: magna_fast and to_magna from magna_accel, the
Model/measure/op_steps machinery from this group's w4lib (which builds on checks/catm3z/w3lin), and
the check-segment filter subprocess switching/checks/catm3z/mk_checkonly_acc.py.
(The weight-3 gate is the bounded-subset variant: for each hit class 3 members would give thousand-
member subsets at ~1e10 triples on the check segment, so only --gate3-quads hit-class quadruples
and --gate3-pairs hit-class triples contribute one member each plus --gate3-random random single
faults, |S| <= 3Q+2P+R.)

Notation: z_r = the E(p_init) single fault (its category is unique),
w_z = p_init/(1-p_init), p_none' = the fault-free probability with the E category removed
(= w2's p_none).
  * weight 1: all single faults i: [z_r, i] to magna, M1_r = p_none' sum_i w_i err.
  * weight 2: class triples {z, a, b} (a < b pairwise distinct non-harmless, != the z class) with
    G_z^G_a^G_b = 0 passing w4lib's exact linear necessary condition -> magna; also {z, h, a}
    (h harmless) == {z, a}. M2_r = p_none' sum err * prod w (without w_z).
  * weight 3: class quadruples {z, a, b, c} (a < b < c pairwise distinct non-harmless, != the z
    class): for each a, b > a compute t = G_z^G_a^G_b, look up c > b with G_c = t in the
    G-sorted class table, pass the exact linear necessary condition, and hand the survivors
    (category-distinct representatives) to magna; the mass uses w4lib.measure (Mobius inversion,
    the four classes pairwise distinct). Also {z, h, a, b} (h harmless) == {z, a, b}: the harmless
    class measure times the weight-2 malignant class triples. Quadruples with a repeated class
    {z, a, a', b} == {z, b} and {z, h, h', a} == {z, a}: zero when weight-1 malignancy is zero
    (the script asserts Zbar x weight 1 = 0 before trusting the weight-3 numbers; otherwise it
    only counts). M3_r = p_none' sum err * prod w (without w_z).
  * contribution = sum_r w_z (M1_r + M2_r + M3_r); dZbar = contribution / A0 (A0 = the same-
    convention w2 A0_used). Also reported per weight.
  * gates:
      w2: --gate2-rings: for the given rings, sample --gate2-row-frac of the rows i and brute
        [z, i, j] over all j; every err > 0 pair must land in a hit class triple (or a harmless
        combination) with the same err.
      w3: --gate3-rings: for the given rings, take the single-fault subset S (at most
        --gate3-per-class members of each weight-3 / weight-2 hit class + --gate3-random random
        ones) and brute all triples within S (categories pairwise distinct) as [z, i, j, k]; every
        err > 0 triple, reduced by class, must land in a weight-3 hit class quadruple, {h}+weight-2
        hit, or (repeated class => weight 1, expected 0); the err must match the hit value. Plus a
        member-replacement check (20 rounds per hit class quadruple).

    python -I zbar123b.py --tag <name> --clifft <r2 clifft> --meta <r2 meta> --base <r2 base.magna> \
        --w2 <w2_full.json> --sec full --out <json> [--gate2-rings 0 --gate2-row-frac 0.003] [--gate3-rings 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                               # repository root
sys.path.insert(0, str(HERE))                             # -I mode: the script dir is not on sys.path
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT / "magna_accel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import magna_fast as mf  # noqa: E402
from to_magna import convert  # noqa: E402
from w4lib import Model, measure, op_steps  # noqa: E402

CM = REPO_ROOT / "switching" / "checks" / "catm3z"
P_INIT = 3.356e-07


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def jl(p):
    return json.loads(Path(p).read_text())


ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--clifft", required=True)
ap.add_argument("--meta", required=True)
ap.add_argument("--base", required=True, help="the existing base.magna (with E dropped it must equal the keep-e one)")
ap.add_argument("--chk-base", default=None, help="--sec chk: the existing chkop.base.magna")
ap.add_argument("--w2", required=True, help="the same-convention w2 json (p_none, A0_used)")
ap.add_argument("--sec", choices=["full", "chk"], required=True)
ap.add_argument("--mgdir", required=True, help="directory holding the keep-e magna files")
ap.add_argument("--out", required=True)
ap.add_argument("--rings", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--no-w3", action="store_true")
ap.add_argument("--gate2-rings", default="")
ap.add_argument("--gate2-row-frac", type=float, default=0.0)
ap.add_argument("--gate3-rings", default="")
ap.add_argument("--gate3-quads", type=int, default=40)
ap.add_argument("--gate3-pairs", type=int, default=40)
ap.add_argument("--gate3-random", type=int, default=200)
ap.add_argument("--gate-seed", type=int, default=5)
a = ap.parse_args()
out = Path(a.out)
assert not out.exists(), f"{out} already exists, refusing to overwrite"
T0 = time.time()
meta = jl(a.meta)
mgdir = Path(a.mgdir)
mgdir.mkdir(parents=True, exist_ok=True)
keep = mgdir / f"{a.tag}_r2_keepE.base.magna"
txt = convert(Path(a.clifft).read_text(), list(range(meta["num_detectors"])))
if keep.exists():
    assert keep.read_text() == txt
else:
    keep.write_text(txt)


def stripE(p):
    return "\n".join(x for x in Path(p).read_text().splitlines() if not x.startswith("E(")) + "\n"


assert stripE(keep) == Path(a.base).read_text(), "keep-e with E dropped differs from the existing base"
mg = keep
if a.sec == "chk":
    mg = mgdir / f"{a.tag}_r2_keepE_chkop.base.magna"
    filt = CM / "mk_checkonly_acc.py"
    if not mg.exists():
        subprocess.run([sys.executable, "-I", str(filt), str(keep), a.meta, str(mg)], check=True)
    assert stripE(mg) == Path(a.chk_base).read_text(), "keep-e chkop with E dropped differs from the existing chkop"
M = Model(str(mg), 10)
fc = M.fc
n = fc.n
w = fc.prob / (1 - fc.pcat[fc.cat])
ring_q = {}
for k, v in meta["roles"].items():
    if v.startswith("d7:"):
        ring_q.setdefault(int(v.split(":")[2][1:]), set()).add(int(k))
zidx = {}
for i in range(n):
    if abs(fc.prob[i] - P_INIT) < 1e-15 and all(p == "Z" for p, _ in fc.paulis[i]):
        qs = {q for _, q in fc.paulis[i]}
        r = [r for r, s in ring_q.items() if s == qs]
        assert len(r) == 1
        zidx[r[0]] = i
assert sorted(zidx) == list(range(10)), zidx
zcats = {int(fc.cat[i]) for i in zidx.values()}
for i in zidx.values():
    assert (fc.cat == fc.cat[i]).sum() == 1
pn_prime = fc.p_none / float(np.prod(1 - fc.pcat[sorted(zcats)]))
isz = np.zeros(n, bool)
isz[list(zidx.values())] = True
wz = P_INIT / (1 - P_INIT)
step = op_steps(mg, meta, set(int(x) for x in fc.op if x >= 0))
st = [step[int(fc.op[i])] for i in range(n)]
ref_w2 = jl(a.w2)
A0 = ref_w2["A0_used"]
assert abs(pn_prime - ref_w2["p_none"]) <= 1e-12 * pn_prime, (pn_prime, ref_w2["p_none"])
cats_all = M.cat_tables()
zcls = {r: int(M.lcls[i]) for r, i in zidx.items()}
for r in zcls:
    assert len(M.members[zcls[r]]) == 1, "the z class has more than one member"
harm = set(M.harmless)
nh = np.array([k for k in range(M.K) if k not in harm and k not in set(zcls.values())], np.int64)
Gs = M.G[nh]
o = np.argsort(Gs, kind="stable")
Gsort, pos_sorted = Gs[o], o                      # pos_sorted[t] = position within nh
res_r, gate2, gate3 = {}, {}, {}
rings = [int(x) for x in a.rings.split(",")]
others = np.nonzero(~isz)[0]


def tri_w3(cz):
    """{a < b < c} (nh positions) with G_a^G_b^G_c = G_cz, streamed through the linear necessary
    condition (memory saving): returns the surviving {z, a, b, c} class numbers (N, 4)."""
    gz = M.G[cz]
    m = len(nh)
    outs, surv = [], []
    ncoll = 0
    nbuf = 0

    def flush():
        nonlocal outs, nbuf
        if outs:
            t_ = np.concatenate(outs)
            q_ = np.concatenate([np.full((len(t_), 1), cz), t_], 1)
            G_, y_, C_ = M.set_sig(q_)
            surv.append(q_[M.passes(G_, y_, C_)])
        outs, nbuf = [], 0
    for ia in range(m - 2):
        tb = gz ^ Gs[ia] ^ Gs[ia + 1:]
        lo = np.searchsorted(Gsort, tb, "left")
        hi = np.searchsorted(Gsort, tb, "right")
        cnt = hi - lo
        sel = np.nonzero(cnt)[0]
        if not len(sel):
            continue
        c_ = cnt[sel]                                  # vectorized: flatten the [lo, hi) ranges
        ibs = np.repeat(ia + 1 + sel, c_)
        off = np.repeat(lo[sel] - np.concatenate([[0], np.cumsum(c_)[:-1]]), c_)
        cs = pos_sorted[np.arange(int(c_.sum())) + off]
        k_ = cs > ibs
        if k_.any():
            ncoll += int(k_.sum())
            outs.append(np.stack([np.full(int(k_.sum()), nh[ia]), nh[ibs[k_]], nh[cs[k_]]], 1))
            nbuf += int(k_.sum())
        if nbuf > 2_000_000:
            flush()
    flush()
    return (np.concatenate(surv) if surv else np.zeros((0, 4), np.int64)), ncoll


for r in rings:
    t_r = time.time()
    zi = zidx[r]
    cz = zcls[r]
    zc = {int(fc.cat[zi]): np.array([1.0, wz])}
    a0, e0 = fc.evaluate([[zi]])
    # ---- weight 1 (brute)
    acc1, err1 = fc.evaluate(np.stack([np.full(len(others), zi), others], 1))
    m1 = err1 > 0
    M1 = pn_prime * float(np.sum(w[others] * err1))
    w1_steps = defaultdict(float)
    for i, e in zip(others[m1], err1[m1]):
        w1_steps[st[i]] += pn_prime * w[i] * e
    cls_err1 = {}
    for i, e in zip(others, err1):
        k = int(M.lcls[i])
        if k in cls_err1:
            assert abs(cls_err1[k] - e) <= 1e-12, "members of one class give different [z, i] results"
        else:
            cls_err1[k] = float(e)
    # ---- weight 2 (class triples + filter)
    tgt = Gs ^ M.G[cz]
    lo = np.searchsorted(Gsort, tgt, "left")
    hi = np.searchsorted(Gsort, tgt, "right")
    A_, B_ = [], []
    for t in np.nonzero(hi > lo)[0]:
        bb = nh[pos_sorted[lo[t]:hi[t]]]
        bb = bb[bb > nh[t]]
        if len(bb):
            A_.append(np.full(len(bb), nh[t]))
            B_.append(bb)
    n_coll = int(sum(len(x) for x in A_))
    if A_:
        tri = np.stack([np.full(n_coll, cz), np.concatenate(A_), np.concatenate(B_)], 1)
        G, y, C = M.set_sig(tri)
        ok = M.passes(G, y, C)
        cand = tri[ok]
    else:
        cand = np.zeros((0, 3), np.int64)
    hits2 = []
    M2 = 0.0
    n_mal2 = 0
    if len(cand):
        Rr, valid = M.reps(cand[:, 1:])
        rows = np.concatenate([np.full((len(cand), 1), zi), Rr], 1)[valid]
        cv = cand[valid]
        acc2, err2 = fc.evaluate(rows)
        for t in np.nonzero(err2 > 0)[0]:
            cl = [int(x) for x in cv[t]]
            N = measure([zc, cats_all[cl[1]], cats_all[cl[2]]], [0, 1, 2])
            n_mal2 += int(round(N[0]))
            M2 += pn_prime * N[1] / wz * err2[t]
            hits2.append(dict(classes=cl, acc=float(acc2[t]), err=float(err2[t]), n_pairs=int(round(N[0])),
                              mass_cond=float(pn_prime * N[1] / wz * err2[t]),
                              steps=[st[int(x)] for x in rows[t][1:]], example=[mf._desc(fc, int(x)) for x in rows[t]],
                              idx=[int(x) for x in rows[t]]))
        n_valid2, n_acc2 = int(valid.sum()), int((acc2 > 0).sum())
    else:
        n_valid2 = n_acc2 = 0
    Mh = 0.0
    nh_mal = 0
    for hc in M.harmless:
        for k, e in cls_err1.items():
            if e > 0 and k != hc:
                N = measure([zc, cats_all[hc], cats_all[k]], [0, 1, 2])
                nh_mal += int(round(N[0]))
                Mh += pn_prime * N[1] / wz * e
    # ---- weight 3 (class quadruples + filter)
    w3 = None
    hits3 = []
    M3 = M3h = 0.0
    if not a.no_w3:
        t3 = time.time()
        cand3, ncoll3 = tri_w3(cz)
        n_mal3 = 0
        n_valid3 = n_acc3 = 0
        if len(cand3):
            R3, valid3 = M.reps(cand3[:, 1:])
            rows3 = np.concatenate([np.full((len(cand3), 1), zi), R3], 1)[valid3]
            cv3 = cand3[valid3]
            acc3, err3 = fc.evaluate(rows3)
            n_valid3, n_acc3 = int(valid3.sum()), int((acc3 > 0).sum())
            for t in np.nonzero(err3 > 0)[0]:
                cl = [int(x) for x in cv3[t]]
                N = measure([zc] + [cats_all[x] for x in cl[1:]], [0, 1, 2, 3])
                n_mal3 += int(round(N[0]))
                mc = pn_prime * N[1] / wz * err3[t]
                M3 += mc
                hits3.append(dict(classes=cl, acc=float(acc3[t]), err=float(err3[t]), n_triples=int(round(N[0])),
                                  mass_cond=float(mc), steps=[st[int(x)] for x in rows3[t][1:]],
                                  example=[mf._desc(fc, int(x)) for x in rows3[t]], idx=[int(x) for x in rows3[t]]))
        # {z, h, a, b} == {z, a, b}
        n3h = 0
        for hc in M.harmless:
            for h in hits2:
                cl = h["classes"]
                N = measure([zc, cats_all[hc], cats_all[cl[1]], cats_all[cl[2]]], [0, 1, 2, 3])
                n3h += int(round(N[0]))
                M3h += pn_prime * N[1] / wz * h["err"]
        # member-replacement check
        vr = np.random.default_rng(r + 300)
        nv = nbad = 0
        for h in hits3:
            rr = []
            for _ in range(20):
                pick = [zi] + [int(vr.choice(M.members[c])) for c in h["classes"][1:]]
                if len({int(fc.cat[x]) for x in pick}) == 4:
                    rr.append(pick)
            if rr:
                x_, y_ = fc.evaluate(np.array(rr, np.int64))
                nv += len(rr)
                nbad += int(((x_ != h["acc"]) | (y_ != h["err"])).sum())
        w3 = dict(n_G_collisions=int(ncoll3), n_filter_survivors=int(len(cand3)), n_valid=n_valid3,
                  n_accepting=n_acc3,
                  n_malignant_class_quads=len(hits3), n_malignant_triples=n_mal3, M_cond=M3,
                  harmless_combo=dict(n=n3h, M_cond=M3h), member_verify=dict(n=nv, mismatch=nbad),
                  valid_premise_w1_zero=bool(not m1.any()), seconds=time.time() - t3,
                  hits=sorted(hits3, key=lambda h: -h["mass_cond"])[:40])
        # step-combination summary
        by = defaultdict(float)
        for h in hits3:
            by["+".join(sorted(h["steps"]))] += h["mass_cond"]
        w3["by_steps_top"] = dict(sorted(by.items(), key=lambda t: -t[1])[:20])
    res_r[str(r)] = dict(z_alone=dict(acc=float(a0[0]), err=float(e0[0])),
                         w1=dict(n_err_pos=int(m1.sum()), n_acc_pos=int((acc1 > 0).sum()), M_cond=M1,
                                 by_step=dict(sorted(w1_steps.items(), key=lambda t: -t[1])[:20])),
                         w2=dict(n_G_collisions=n_coll, n_filter_survivors=int(len(cand)), n_valid=n_valid2,
                                 n_accepting=n_acc2, n_malignant_class_triples=len(hits2),
                                 n_malignant_pairs=n_mal2,
                                 M_cond=M2, harmless_combo=dict(n=nh_mal, M_cond=Mh),
                                 hits=sorted(hits2, key=lambda h: -h["mass_cond"])[:30]),
                         w3=w3)
    print(r, "z", float(a0[0]), float(e0[0]), "w1 err>0", int(m1.sum()), f"M1={M1:.3e}", "w2 mal", len(hits2),
          f"M2={M2:.3e}",
          "w3", None if w3 is None else (w3["n_G_collisions"], w3["n_filter_survivors"], len(hits3), f"M3={M3:.3e}",
                                         f"M3h={M3h:.3e}"),
          f"[{time.time() - t_r:.0f}s]", flush=True)
    # ---- gate (weight 2)
    if str(r) in a.gate2_rings.split(",") and a.gate2_row_frac > 0:
        t0 = time.time()
        rng = np.random.default_rng(a.gate_seed + r)
        rows_i = others if a.gate2_row_frac >= 1 else np.sort(
            rng.choice(others, max(1, int(len(others) * a.gate2_row_frac)), replace=False))
        hitset = {tuple(sorted(h["classes"][1:])): h["err"] for h in hits2}
        ne = nmiss = nerrdiff = 0
        for s0 in range(0, len(rows_i), 8):
            bi, bj = [], []
            for i in rows_i[s0:s0 + 8]:
                j = others[(fc.cat[others] != fc.cat[i]) & (others != i)]
                bi.append(np.full(len(j), i))
                bj.append(j)
            I, J = np.concatenate(bi), np.concatenate(bj)
            _, ee = fc.evaluate(np.stack([np.full(len(I), zi), I, J], 1))
            ne += len(I)
            for x, y_, e in zip(I[ee > 0], J[ee > 0], ee[ee > 0]):
                kx, ky = int(M.lcls[x]), int(M.lcls[y_])
                if kx in harm or ky in harm:
                    other = ky if kx in harm else kx
                    if abs(cls_err1.get(other, -1) - e) > 1e-12:
                        nerrdiff += 1
                    continue
                if kx == ky:
                    nmiss += 1
                    continue
                key = tuple(sorted((kx, ky)))
                if key not in hitset:
                    nmiss += 1
                elif abs(hitset[key] - e) > 1e-12:
                    nerrdiff += 1
        gate2[str(r)] = dict(ring=r, row_frac=a.gate2_row_frac, n_rows=int(len(rows_i)), n_evaluated=ne,
                             n_missing_in_filter=nmiss, n_err_mismatch=nerrdiff, seconds=time.time() - t0)
        print("gate2", gate2[str(r)], flush=True)
    # ---- gate (weight 3)
    if w3 is not None and str(r) in a.gate3_rings.split(","):
        t0 = time.time()
        rng = np.random.default_rng(a.gate_seed + 100 + r)
        S = set()
        pick3 = [hits3[i] for i in rng.permutation(len(hits3))[:a.gate3_quads]]
        pick2 = [hits2[i] for i in rng.permutation(len(hits2))[:a.gate3_pairs]]
        for h in pick3 + pick2:
            for x in h["idx"][1:]:                    # already-verified category-distinct representatives
                S.add(int(x))
        S.update(int(x) for x in rng.choice(others, a.gate3_random, replace=False))
        S = np.array(sorted(S - set(zidx.values())), np.int64)
        hit3 = {tuple(sorted(h["classes"][1:])): h["err"] for h in hits3}
        hit2 = {tuple(sorted(h["classes"][1:])): h["err"] for h in hits2}
        ne = nmiss = nerrdiff = n_pos = 0
        miss_ex = []
        cS = fc.cat[S]
        for ia in range(len(S) - 2):
            for ib in range(ia + 1, len(S) - 1):
                if cS[ib] == cS[ia]:
                    continue
                kk = np.arange(ib + 1, len(S))
                kk = kk[(cS[kk] != cS[ia]) & (cS[kk] != cS[ib])]
                if not len(kk):
                    continue
                rows = np.stack([np.full(len(kk), zi), np.full(len(kk), S[ia]), np.full(len(kk), S[ib]), S[kk]], 1)
                _, ee = fc.evaluate(rows)
                ne += len(kk)
                for t in np.nonzero(ee > 0)[0]:
                    n_pos += 1
                    ks = [int(M.lcls[x]) for x in rows[t][1:]]
                    e = float(ee[t])
                    nonh = [k for k in ks if k not in harm]
                    # same-class members cancel pairwise
                    red = []
                    for k in nonh:
                        if k in red:
                            red.remove(k)
                        else:
                            red.append(k)
                    key = tuple(sorted(red))
                    if len(key) == 3:
                        ref = hit3.get(key)
                    elif len(key) == 2:
                        ref = hit2.get(key)
                    elif len(key) == 1:
                        ref = cls_err1.get(key[0])
                    else:
                        ref = None
                    if ref is None:
                        nmiss += 1
                        if len(miss_ex) < 10:
                            miss_ex.append(dict(idx=[int(x) for x in rows[t]], classes=ks, err=e))
                    elif abs(ref - e) > 1e-12:
                        nerrdiff += 1
        gate3[str(r)] = dict(ring=r, n_subset=int(len(S)), n_quads_seeded=len(pick3), n_pairs_seeded=len(pick2),
                             n_evaluated=ne, n_err_pos=n_pos, n_missing_in_filter=nmiss,
                             n_err_mismatch=nerrdiff, missing_examples=miss_ex, seconds=time.time() - t0)
        print("gate3", gate3[str(r)], flush=True)

tot = {k: sum(wz * (v[k]["M_cond"] + (v[k]["harmless_combo"]["M_cond"] if k != "w1" else 0.0))
              for v in res_r.values() if v[k])
       for k in ("w1", "w2", "w3")}
contrib = sum(tot.values())
res = dict(task="dZbar: Zbar input x circuit weight-1/2/3 faults", tag=a.tag, sec=a.sec, rings=rings,
           script=str(Path(__file__).resolve()), script_md5=md5(__file__),
           p=1e-3, noise="uniform", p_init=P_INIT, w_z=wz, post="all detectors (rounds13=2)",
           input=dict(clifft=a.clifft, clifft_md5=md5(a.clifft), magna=str(mg), magna_md5=md5(mg), base=a.base,
                      base_md5=md5(a.base), w2=a.w2),
           model=M.stats, p_none_prime=pn_prime, A0=A0, per_ring=res_r, gate2=gate2, gate3=gate3,
           total=dict(contrib=contrib, contrib_by_weight=tot, delta=contrib / A0 * (10 / len(rings)),
                      delta_by_weight={k: v / A0 * (10 / len(rings)) for k, v in tot.items()},
                      note="delta scaled to 10 rings; when only some rings were computed the value is "
                           "extrapolated by ring symmetry (x 10/len(rings))"),
           seconds=time.time() - T0,
           peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
print(json.dumps(res["total"]))
