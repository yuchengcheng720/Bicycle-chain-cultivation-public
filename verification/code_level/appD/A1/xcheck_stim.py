"""Independent stim check of the logical-action rule at the first switch.

Prepare 2l Steane blocks (same orientation) in |0̄> (Z test) or |+̄> (X test) on every ring, apply a
Pauli error E, measure every BC(l,7) check of both types (stim TableauSimulator.measure_observable),
then verify:
  (a) every I1 product of check outcomes takes its noiseless value 0 (E passes hard postselection);
  (b) each ring logical (Z̄_r for |0̄> input, X̄_r for |+̄>) is deterministic after the switch and equals
      (-1)^{parity of E's X part (resp. Z part) on ring r}.
Errors tested: the row-completion family (all x-y translates), and random E ⊥ I1 of weight <= 6.
usage: python xcheck_stim.py L [n_random]
"""
from __future__ import annotations
import sys, random
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
import numpy as np
import stim
from common import check_matrix, steane_G1, intersect_rowspaces, syndrome_ints, nullspace, q

M = 7


def pstr(n, xs=(), zs=()):
    p = stim.PauliString(n)
    for a in xs:
        p[a] = 1 if p[a] == 0 else (2 if p[a] == 3 else p[a])
    for a in zs:
        cur = p[a]
        p[a] = {0: 3, 1: 2, 2: 2, 3: 3}[cur]
    return p


def pauli(n, u, v):
    p = stim.PauliString(n)
    su, sv = set(u), set(v)
    for a in su | sv:
        p[a] = 2 if (a in su and a in sv) else (1 if a in su else 3)
    return p


def run(l, nrand=200, seed=1):
    rng = random.Random(seed)
    n = 14 * l
    H = check_matrix(l, M)
    G1 = steane_G1(l)
    I1 = intersect_rowspaces(G1, H)
    # coefficient vectors c with c H = I1_k
    coef = []
    for k in range(I1.shape[0]):
        A = np.vstack([H, I1[k]]).T
        N = nullspace(A)
        sol = [x for x in N if x[-1] == 1][0] if any(x[-1] == 1 for x in N) else None
        if sol is None:
            # combine nullspace vectors to get last coord 1
            raise RuntimeError
        coef.append(sol[:-1])
    coef = np.array(coef, np.uint8)
    sy = syndrome_ints(I1)
    ringq = [[q(b, i, j, l, M) for j in range(M)] for b in range(2) for i in range(l)]

    # error list
    errs = []
    for i in range(l):
        for j in range(M):
            sup = [q(0, i, j, l, M), q(0, i + 1, j, l, M), q(1, i - 1, j + 1, l, M), q(1, i, j + 4, l, M)]
            for P in "XYZ":
                u = sup if P in "XY" else []
                v = sup if P in "YZ" else []
                errs.append(("row-completion", u, v))
    tries = 0
    while sum(1 for e in errs if e[0] == "random") < nrand and tries < 10 ** 7:
        tries += 1
        w = rng.randint(1, 6)
        sup = rng.sample(range(n), w)
        u = [a for a in sup if rng.random() < 0.6]
        v = [a for a in sup if rng.random() < 0.6]
        su = 0
        for a in u:
            su ^= int(sy[a])
        sv = 0
        for a in v:
            sv ^= int(sy[a])
        if su == 0 and sv == 0 and (u or v):
            errs.append(("random", u, v))
        elif sum(1 for e in errs if e[0] == "control") < 20:
            errs.append(("control", u, v))  # detectable: must FAIL check (a)
    bad = 0
    nchk = 0
    for tag, u, v in errs:
        for basis in "ZX":
            sim = stim.TableauSimulator()
            stabs = []
            for row in G1:
                sup = np.nonzero(row)[0]
                stabs.append(pstr(n, xs=sup))
                stabs.append(pstr(n, zs=sup))
            for rq in ringq:
                stabs.append(pstr(n, zs=rq) if basis == "Z" else pstr(n, xs=rq))
            sim.set_state_from_stabilizers(stabs)
            sim.do(pauli(n, u, v))
            outX = np.array([sim.measure_observable(pstr(n, xs=np.nonzero(r)[0])) for r in H], np.uint8)
            outZ = np.array([sim.measure_observable(pstr(n, zs=np.nonzero(r)[0])) for r in H], np.uint8)
            ok_a = not ((coef.astype(int) @ outX) % 2).any() and not ((coef.astype(int) @ outZ) % 2).any()
            ok_b = True
            for r, rq in enumerate(ringq):
                obs = pstr(n, zs=rq) if basis == "Z" else pstr(n, xs=rq)
                e = sim.peek_observable_expectation(obs)
                par = len(set(u if basis == "Z" else v) & set(rq)) % 2
                if e != (-1) ** par:
                    ok_b = False
            nchk += 1
            if tag == "control":
                if ok_a:
                    bad += 1
                    print("CONTROL PASSED (should fail)", u, v)
                continue
            if not (ok_a and ok_b):
                bad += 1
                print("FAIL", tag, basis, u, v, ok_a, ok_b)
    print(f"l={l}: tested {len(errs)} errors x 2 bases = {nchk} sims; failures = {bad}")
    _rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0.0
    print("peak_RSS_MB", _rss)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    l = int(sys.argv[1])
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    run(l, nr)
