"""Numerical check of Theorem 7(ii). Usage: check.py m l1 l2 sigma seeds
(the realignment sigma is held in the variable k)

Construction: the lambda = 4*l1*l2 ring logical qubits of the old code state are
Bell-paired with lambda reference qubits; all new-code checks (including redundant
ones) are measured one by one in a random order. Checked at every step:
"determined  <=>  anticommutes with no surviving old stabilizer"; deterministic
outcomes equal +1; Q commutes with all previously measured checks of the opposite
type; the correction is an old stabilizer with even weight on every ring; the final
state satisfies all new checks and all Xbar X_ref / Zbar Z_ref correlations; the
encoded counts n - 2*rank = lambda; dim I = (m-1)*l1*l2. Two correction modes:
inline application, and Pauli-frame bookkeeping with one final application.
Negative control: appending a ring operator Xbar_0 must be caught by Zbar_0 Z_ref.
"""
import sys, random, time
try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BC_ALG = ROOT / "bc_algebra"
if str(BC_ALG) not in sys.path:
    sys.path.insert(0, str(BC_ALG))
import bc_code as bc, stim
m, l1, l2, k, ns = map(int, sys.argv[1:6])
N1, N2 = 2*l1, 2*l2; n = N1*N2*m; lam = N1*N2
q = lambda b1, b2, j: (b1*N2+b2)*m+j % m
def rows(l, outer, old):
    R = []
    for o in range(outer):
        for t in bc.check_terms(l, m):
            v = 0
            for x in t:
                b, rest = divmod(x, l*m); i, j = divmod(rest, m); ring = b*l+i
                v ^= 1 << (q(ring, o, j) if old else q(o, ring, k*j))
            R.append(v)
    return R
H1 = rows(l1, N2, True); H2 = rows(l2, N1, False)
RING = [((1 << m)-1) << (r*m) for r in range(lam)]
par = lambda a, b: bin(a & b).count('1') & 1
def basis(V):
    B = {}; out = []
    for v in V:
        x = v
        while x:
            h = x.bit_length()-1
            if h in B: x ^= B[h]
            else: B[h] = x; out.append(v); break
    return out
b1 = basis(H1); b2 = basis(H2); r1, r2 = len(b1), len(b2)
assert all(par(a, b) == 0 for a in H2 for b in H2[:50]), 'new checks not commuting'
assert all(par(a, r) == 0 for a in H1+H2 for r in RING), 'rings not commuting with checks'
assert n-2*r1 == lam and n-2*r2 == lam, (n, r1, r2, lam)
dimI = r1+r2-len(basis(b1+b2)); assert dimI == (m-1)*l1*l2, (dimI,)
def ps(sup, p, extra=None):
    s = stim.PauliString(n+lam)
    for i in range(n):
        if sup >> i & 1: s[i] = p
    if extra is not None: s[n+extra] = p
    return s
def solve(B, o):
    """find e with par(B[i], e) = o[i]: Gaussian elimination"""
    A = [(B[i], o[i]) for i in range(len(B))]; piv = []
    for i in range(len(A)):
        a, c = A[i]
        for pa, pc, h in piv:
            if a >> h & 1: a ^= pa; c ^= pc
        A[i] = (a, c)
        assert a
        h = a.bit_length()-1
        for j, (pa, pc, hh) in enumerate(piv):
            if pa >> h & 1: piv[j] = (pa ^ a, pc ^ c, hh)
        piv.append((a, c, h))
    e = 0
    for a, c, h in piv:
        if c: e |= 1 << h
    return e
def app(sim, sup, g):
    for i in range(n):
        if sup >> i & 1: g(i)
def prepare(seed):
    sim = stim.TableauSimulator(seed=seed); sim.set_num_qubits(n+lam)
    oz = [sim.measure_observable(ps(v, 'Z')) for v in b1]
    e = solve(b1, [int(x) for x in oz]); app(sim, e, sim.x)
    ox = [sim.measure_observable(ps(v, 'X')) for v in b1]
    e = solve(b1, [int(x) for x in ox]); app(sim, e, sim.z)
    for r in range(lam):
        if sim.measure_observable(ps(RING[r], 'X', r)): sim.z(n+r)
        if sim.measure_observable(ps(RING[r], 'Z', r)): sim.x(n+r)
    assert all(sim.peek_observable_expectation(ps(v, 'Z')) == 1 and sim.peek_observable_expectation(ps(v, 'X')) == 1 for v in b1[:20])
    return sim
def bell(sim):
    return all(sim.peek_observable_expectation(ps(RING[r], p, r)) == 1 for r in range(lam) for p in 'XZ')
stat = dict(det=0, rand=0, flip=0)
def run(seed, inline):
    rnd = random.Random(seed); sim = prepare(seed)
    assert bell(sim)
    seq = [('Z', v) for v in H2]+[('X', v) for v in H2]; rnd.shuffle(seq)
    old = {'X': list(b1), 'Z': list(b1)}  # old stabilizers still commuting with the measured checks, per operator type
    corr = {'X': 0, 'Z': 0}; done = []
    for typ, p in seq:
        opp = 'X' if typ == 'Z' else 'Z'
        anti = [g for g in old[opp] if par(g, p)]
        exp = sim.peek_observable_expectation(ps(p, typ))
        if inline:
            assert (exp == 0) == bool(anti), 'case split'
            if not anti: assert exp == 1, 'determined but not +1'
        out = int(sim.measure_observable(ps(p, typ)))
        if not inline: out ^= par(corr[opp], p)
        if not anti:
            stat['det'] += 1
            assert out == 0
            continue
        stat['rand'] += 1
        Q = anti[0]
        assert all(par(Q, d) == 0 for t, d in done if t != opp)
        old[opp] = [(g ^ Q if par(g, p) else g) for g in old[opp] if g != Q]
        if out:
            stat['flip'] += 1
            corr[opp] ^= Q
            if inline: app(sim, Q, sim.x if opp == 'X' else sim.z)
        done.append((typ, p))
    if not inline:
        app(sim, corr['X'], sim.x); app(sim, corr['Z'], sim.z)
    # the correction is an old stabilizer, even weight on every ring
    for c in corr.values():
        assert all(par(c, r) == 0 for r in RING)
        assert len(basis(b1+[c])) == r1
    assert all(sim.peek_observable_expectation(ps(p, t)) == 1 for p in b2 for t in 'XZ'), 'new signs'
    assert bell(sim), 'logical changed'
    # negative control: the ring operator Xbar_0 must be caught
    app(sim, RING[0], sim.x)
    assert sim.peek_observable_expectation(ps(RING[0], 'Z', 0)) == -1
t = time.time()
for s in range(ns):
    run(1000+s, True); run(2000+s, False)
_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024 if resource else 0
print(f'PASS m={m} l1={l1} l2={l2} sigma={k} n={n} lam={lam} r1={r1} r2={r2} dimI={dimI} checks={2*len(H2)} seeds={ns}x2 {stat} {time.time()-t:.0f}s peakMB={_rss}', flush=True)
