# -*- coding: utf-8 -*-
"""_plog -- hash-prescreened enumeration of the leading-order logical failure (given acceptance)
P3 / P4 (used by checks/distance.py and checks/route2_verify.py).

Leading-order logical failure (given acceptance) from the non-decomposed DEM:
P3 = sum over 3-sets {i,j,k} of distinct signatures with d_i^d_j^d_k=0, l_i^l_j^l_k!=0 of p_i p_j p_k
P4 = sum over 4-sets with zero detector xor and nonzero obs of prod p   (each 4-set found via its
     3 pair-splits: P4 = (1/3) sum_dv sum_{a<b} S_a S_b, S_a = sum of p_i p_j over pairs with
     d_i^d_j=dv and l_i^l_j=a; valid since wt1=wt2=0 so split pairs never share an index)
Conditional on acceptance the e^-lambda factors cancel to leading order.

The numerics are frozen (hash rng seeded default_rng(1), NB = 16, shift = 60, fixed accumulation
order), so the output is bit-stable. The hash prescreen has no false negatives (equal detector
bitmasks imply equal hashes); hash survivors are confirmed against the exact detector-bitmask
dict, so n3/P3 themselves are exact and exhaustive (each triple counted once as i<j<k), and P4
groups by exact d_a^d_b, l_a^l_b after bucketing on the hash. The enumeration is reconciled
bit-for-bit against the plain-dictionary enumerator in checks/distance.py on the uniform routes
(tests/test_distance.py).
"""
import numpy as np

def sigs(dem):
    rng = np.random.default_rng(1); R = rng.integers(0, 2**63, size=dem.num_detectors, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    P = {}; Hh = {}
    for e in dem.flattened():
        if e.type != 'error': continue
        det = obs = 0; h = np.uint64(0)
        for t in e.targets_copy():
            if t.is_relative_detector_id(): det ^= 1 << t.val; h ^= R[t.val]
            elif t.is_logical_observable_id(): obs ^= 1 << t.val
        if det == 0 and obs == 0: continue
        k = (det, obs); p = e.args_copy()[0]; q = P.get(k, 0.0)
        P[k] = q + p - 2 * q * p; Hh[k] = h
    keys = list(P); return [k[0] for k in keys], [k[1] for k in keys], np.array([P[k] for k in keys]), np.array([Hh[k] for k in keys], dtype=np.uint64)

def run(c):
    d, lg, p, H = sigs(c.detector_error_model(decompose_errors=False))
    keep = [i for i in range(len(d)) if d[i] != 0]          # weight-1 undetectable logicals (e.g. the input E(p_init)) are reported separately as P1
    P1 = float(sum(p[i] for i in range(len(d)) if d[i] == 0 and lg[i]))
    d = [d[i] for i in keep]; lg = [lg[i] for i in keep]; p = p[keep]; H = H[keep]; n = len(d)
    bydet = {}
    for i in range(n): bydet.setdefault(d[i], []).append(i)
    Hs = np.unique(H); P3 = 0.0; n3 = 0
    for i in range(n - 1):
        x = H[i + 1:] ^ H[i]; pos = np.searchsorted(Hs, x); pos[pos >= len(Hs)] = len(Hs) - 1
        for jj in np.nonzero(Hs[pos] == x)[0].tolist():
            j = i + 1 + jj
            for k in bydet.get(d[i] ^ d[j], []):
                if k > j and (lg[i] ^ lg[j] ^ lg[k]): P3 += p[i] * p[j] * p[k]; n3 += 1
    NB = 16; shift = np.uint64(60); P4 = 0.0; n4 = 0.0
    for b in range(NB):
        hs_l, i_l, j_l = [], [], []
        for i in range(n - 1):
            x = H[i + 1:] ^ H[i]; sel = np.nonzero((x >> shift).astype(np.int64) == b)[0]
            if sel.size: hs_l.append(x[sel]); i_l.append(np.full(sel.size, i, np.int32)); j_l.append((sel + i + 1).astype(np.int32))
        hs = np.concatenate(hs_l); ii = np.concatenate(i_l); jj = np.concatenate(j_l); del hs_l, i_l, j_l
        o = np.argsort(hs, kind='stable'); hs, ii, jj = hs[o], ii[o], jj[o]
        brk = np.nonzero(hs[1:] != hs[:-1])[0] + 1; st = np.concatenate(([0], brk)); en = np.concatenate((brk, [hs.size]))
        for r in np.nonzero(en - st >= 2)[0].tolist():
            byv = {}
            for t in range(st[r], en[r]):
                a, bb = int(ii[t]), int(jj[t]); byv.setdefault(d[a] ^ d[bb], {}).setdefault(lg[a] ^ lg[bb], [0.0, 0])
                s = byv[d[a] ^ d[bb]][lg[a] ^ lg[bb]]; s[0] += p[a] * p[bb]; s[1] += 1
            for g in byv.values():
                if len(g) < 2: continue
                v = list(g.values()); tot = sum(x[0] for x in v); sq = sum(x[0] ** 2 for x in v)
                P4 += (tot * tot - sq) / 2 / 3
                tc = sum(x[1] for x in v); sc = sum(x[1] ** 2 for x in v); n4 += (tc * tc - sc) / 2 / 3
        del hs, ii, jj
    return {'P1': P1, 'n_sig': n, 'n3': n3, 'P3': P3, 'n4': n4, 'P4': P4}
