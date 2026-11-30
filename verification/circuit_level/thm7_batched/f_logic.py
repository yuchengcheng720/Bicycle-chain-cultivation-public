"""(f) Noiseless logical-state check: every ring logical is Bell-correlated with one
reference qubit (Xbar_r X_ref, Zbar_r Z_ref); project into the old code C1; measure
all checks of the new code C2; then measure the correlations again.
Statistics: correlations agree shot-by-shot before and after the switch; number of
random outcomes in the new code's first round; the intersection combinations
(x*H1 = y*H2) are deterministic shot-by-shot, and their independent count equals
rank S per operator type.
The realignment sigma is the script's k. Exits 1 if any check fails.
Usage: python f_logic.py m l1 l2 sigma shots"""
import sys
import numpy as np
import stim
import gridlib as gl

m, l1, l2, k, shots = map(int, sys.argv[1:6])
G = gl.build(m, l1, l2, k)
H1, H2, R, S, n = G["H1"], G["H2"], G["R"], G["S"], G["n"]
gf2 = gl.gf2
ref0 = n; nr = R.shape[0]


def mpp(P, rows, extra=None):
    out = []
    for kk, row in enumerate(rows):
        t = [f"{P}{q}" for q in np.nonzero(row)[0]]
        if extra is not None: t.append(f"{P}{extra[kk]}")
        out.append("*".join(t))
    return "MPP " + " ".join(out)


c = stim.Circuit()
refs = [ref0 + r for r in range(nr)]
c += stim.Circuit(mpp("X", H1)); c += stim.Circuit(mpp("Z", H1))
c += stim.Circuit(mpp("X", R, refs)); c += stim.Circuit(mpp("Z", R, refs))
nb = 2 * len(H1) + 2 * nr
c += stim.Circuit(mpp("X", H2)); c += stim.Circuit(mpp("Z", H2))
c += stim.Circuit(mpp("X", R, refs)); c += stim.Circuit(mpp("Z", R, refs))
s = c.compile_sampler(seed=1).sample(shots).astype(np.uint8)
before = s[:, 2 * len(H1):nb]; mid = s[:, nb:nb + 2 * len(H2)]; after = s[:, nb + 2 * len(H2):]
rand = mid.std(0) > 0
Nn = gf2.left_nullspace(np.vstack([H1, H2]))
X1, Y2 = Nn[:, :len(H1)], Nn[:, len(H1):]
m1, m2 = len(H1), len(H2)
ok = True; per_type = {}
for typ, off1, off2 in (("X", 0, 0), ("Z", m1, m2)):
    old = s[:, off1:off1 + m1]; new = mid[:, off2:off2 + m2]
    lhs = old.astype(int) @ X1.T % 2; rhs = new.astype(int) @ Y2.T % 2
    ok_t = bool((lhs == rhs).all()); ok &= ok_t
    # number of independent intersection detectors = rank(x*H1) = rank S (per type)
    per_type[typ] = dict(combos=len(Nn), deterministic=ok_t, independent=gf2.rank((X1.astype(int) @ H1 % 2).astype(np.uint8)))
w = Y2.sum(1)
out = dict(m=m, l1=l1, l2=l2, k=k, shots=shots, seed=1, n=n, n_rings=nr,
           bell_corr_count=2 * nr, bell_same_before_after=bool((before == after).all()),
           new_checks=int(mid.shape[1]), new_random=int(rand.sum()), new_deterministic=int((~rand).sum()),
           rank_S_per_type=len(S), first_layer_detectors_per_type=per_type, all_combos_deterministic=bool(ok),
           new_checks_per_detector=dict(min=int(w[w > 0].min()), median=float(np.median(w[w > 0])), max=int(w.max())))
print(out, flush=True)
print(gl.dump(f"f_logic_m{m}_l{l1}{l2}_k{k}_s{shots}.json", out))
if not (ok and out["bell_same_before_after"]
        and all(v["independent"] == len(S) for v in per_type.values())):
    sys.exit("f_logic: FAIL")
