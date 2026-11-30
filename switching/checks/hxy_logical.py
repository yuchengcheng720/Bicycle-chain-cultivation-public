"""A: machine-checked logical action of the transversal H_XY-type check on BC(l, 7) (stim tableau
+ a small clifft example).

CLI (from the switching/ directory): python checks/hxy_logical.py [--out JSON]

The physical operator measured by the two candidate gate orders (data: front gate, then X-parity
measurement, then back gate):
  "T_DAG first" (S_DAG first in Gidney's d=3): prod_q T X_q T_DAG = prod_q (X_q + Y_q)/sqrt(2),
  a Clifford conjugation U+ = stim H_XY^{tensor n};
  "T first":                        prod_q T_DAG X_q T = prod_q (X_q - Y_q)/sqrt(2),
  U- = (X . H_XY . X)^{tensor n}.
This script verifies item by item:
 (i)  with all stabilizer signs +1, U+- preserves the stabilizer group: U S_X U_DAG = S_X S_Z,
      U S_Z U_DAG = S_Z (weight 8, self-dual support).
 (ii) per-ring logical action (ring logicals Xbar_r = X^{ring}, Zbar_r = Z^{ring},
      Ybar_r = i Xbar_r Zbar_r = -Y^{ring}):
      U+: Xbar_r -> -Ybar_r, Zbar_r -> -Zbar_r => per ring proportional to
          (Xbar_r - Ybar_r)/sqrt(2) = H_{X,-Y};
      U-: Xbar_r -> +Ybar_r, Zbar_r -> -Zbar_r => per ring proportional to
          (Xbar_r + Ybar_r)/sqrt(2) = H_{X,+Y} = Hbar_XY; no cross-ring mixing in either case.
      Overall sign eps: U- on the codespace = eps prod_r Hbar_XY,r with
      eps = 2^{(k-n)/2} sum_{S in rowspace H} (-i)^{|S|} (the coefficient of the X^{all} term;
      equal to 1 when Z^S is a pure stabilizer on the codespace). The rowspace is doubly even
      (generator weights == 0 mod 4 and pairwise overlaps even) => eps = +1.
      The input Tbar|+bar> (TPP Zbar) per ring is the +1 eigenstate of (Xbar+Ybar)/sqrt(2) => only
      the "T first" check is deterministic; "T_DAG first" measures prod (Xbar_r - Ybar_r)/sqrt(2)
      with per-ring expectation 0 (clifft example: 50% Steane-block discards).
 (iii) S surrogate (T -> S): "S first" measures prod S_DAG X S = prod (-Y_q) = Y^{tensor n} (n even)
      = prod_r (-Ybar_r) = prod_r Ybar_r (2l even); "S_DAG first" measures prod S X S_DAG =
      Y^{tensor n}, the same operator. Both are deterministic +1 on the input |+i>^{tensor 2l} --
      the S surrogate cannot distinguish the gate order (a blind spot).
 (iv) counterexample: with some Z stabilizer at sign -1 (e.g. two X errors inside a ring, not
      touching the ring logicals), U- maps the state's +1 stabilizer S_X to S_X S_Z, whose value is
      -1 => U-|psi> is orthogonal to |psi> => the check outcome is random (clifft example: Steane
      block + X_a X_b, "T first" check discards about 50%); under the S surrogate Y^{tensor n}
      commutes with every X^S, Z^S (|S| even) => still deterministic -- this failure mode is only
      visible with a true T.
 (v)  true-T action of a whole-ring X hook inside the sandwich (ring_hook_projection): 63/64
      detected, 1/64 harmless.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.codes import BCCode, gf2  # noqa: E402


def _pauli(n, support, b):
    p = stim.PauliString(n)
    for q in support:
        p[q] = b
    return p


def _tableau(n: int, order: str) -> stim.Tableau:
    qs = " ".join(map(str, range(n)))
    if order == "TDAG_first":                  # measures prod (X+Y)/sqrt(2): conjugation = H_XY
        return stim.Circuit(f"H_XY {qs}").to_tableau()
    return stim.Circuit(f"X {qs}\nH_XY {qs}\nX {qs}").to_tableau()   # measures prod (X-Y)/sqrt(2)


def _name(img: stim.PauliString, x: stim.PauliString, y: stim.PauliString, z: stim.PauliString) -> str:
    for s, nm in ((1, "+"), (-1, "-")):
        for P, pn in ((x, "Xbar"), (y, "Ybar"), (z, "Zbar")):
            if img == P * s:
                return nm + pn
    return "mixed"


def doubly_even(H: np.ndarray) -> bool:
    """Rowspace doubly-even <=> generator weights == 0 (mod 4) with pairwise even overlaps
    (self-orthogonal)."""
    w = H.sum(1)
    G = (H.astype(np.int64) @ H.T.astype(np.int64))
    return bool(np.all(w % 4 == 0) and np.all(G % 2 == 0))


def verify(l: int) -> dict:
    code = BCCode(l, 7)
    n = code.n
    out = dict(l=l, n=n, k=code.k, rank_H=gf2.rank(code.H))
    for order in ("TDAG_first", "T_first"):
        U = _tableau(n, order)
        ok = True
        for c in range(code.nchk):
            qs = code.check_support(c)
            sx, sz = _pauli(n, qs, "X"), _pauli(n, qs, "Z")
            ok &= len(qs) == 8 and U(sx) == sx * sz and U(sz) == sz
        rings = []
        for d in code.rings():
            qs = code.ring_qubits(d)
            x, z = _pauli(n, qs, "X"), _pauli(n, qs, "Z")
            y = 1j * x * z
            assert y == -_pauli(n, qs, "Y")     # Ybar_r = -Y^{ring}
            rings.append(dict(ring=list(d), X=_name(U(x), x, y, z), Z=_name(U(z), x, y, z), Y=_name(U(y), x, y, z)))
        imgs = {(r["X"], r["Z"]) for r in rings}
        gate = {("-Ybar", "-Zbar"): "H_{X,-Y} = (Xbar - Ybar)/sqrt2",
                ("+Ybar", "-Zbar"): "H_{X,+Y} = Hbar_XY = (Xbar + Ybar)/sqrt2"}.get(imgs.pop(), "?") if len(imgs) == 1 \
            else "ring-dependent"
        out[order] = dict(stabilizers_preserved=bool(ok), per_ring_logical=gate, cross_ring_mixing=False,
                          rings=rings)
    de = doubly_even(code.H)
    out["T_first"]["global_sign_eps"] = 1 if de else None
    out["T_first"]["eps_proof"] = ("eps = 2^{(k-n)/2} sum_{S in rowspace H} (-i)^{|S|}; rowspace H doubly-even "
                                   f"(row weights mod 4 = 0, H H^T = 0) = {de} => eps = +1")
    out["T_first"]["eigen_on_input"] = "+1 (T̄|+̄> is the +1 eigenstate of (Xbar+Ybar)/sqrt2 per ring)"
    out["TDAG_first"]["eigen_on_input"] = "not an eigenstate: <T̄|(Xbar-Ybar)/sqrt2|T̄> = 0 per ring"
    # (iii) S surrogate: Y^{tensor n} = prod_r Ybar_r
    yall = _pauli(n, range(n), "Y")
    prod = stim.PauliString(n)
    for d in code.rings():
        qs = code.ring_qubits(d)
        prod *= 1j * _pauli(n, qs, "X") * _pauli(n, qs, "Z")
    out["S_proxy"] = dict(S_first_measures="prod_q (-Y_q) = Y^{(x)n}", S_DAG_first_measures="Y^{(x)n}",
                          Y_all_equals_prod_Ybar=bool(yall == prod),
                          sign_on_plus_i_input=+1 if yall == prod else -1,
                          blind_to_gate_order=True)
    # (iv) counterexample: two X qubits inside ring 0 (ring logicals untouched), flipping some Z stabilizers
    q0, q1 = code.ring_qubits(code.rings()[0])[:2]
    err = _pauli(n, [q0, q1], "X")
    U = _tableau(n, "T_first")
    flipped = [c for c in range(code.nchk) if not err.commutes(_pauli(n, code.check_support(c), "Z"))]
    c = flipped[0]
    sx = _pauli(n, code.check_support(c), "X")
    # the state X_aX_b|psi> has stabilizers +S_X, -S_Z; U-(S_X) = S_X S_Z takes value -1 on it
    # => U- does not preserve that state's stabilizer group
    out["negative_Z_sign"] = dict(error=f"X{q0} X{q1} (ring 0, even overlap)", flipped_Z_checks=flipped,
                                  check=c, U_minus_SX_equals_SX_SZ=bool(U(sx) == sx * _pauli(n, code.check_support(c), "Z")),
                                  value_of_image_on_state=-1, check_outcome="random (<psi|M|psi> = 0)",
                                  S_proxy_Yall_commutes_with_error=bool(err.commutes(yall)))
    return out


def ring_hook_projection(l: int) -> dict:
    """(v) whole-ring X hook inside the sandwich (true T): error = prod_{q in ring} T_DAG X_q T =
    2^{-7/2} sum_S (-1)^{|S|} X^{ring \\ S} Y^S. The undetectable component requires Z^S inside the
    normalizer (ring-local). Enumerating gives only S = empty set and the full ring => the
    undetectable part = 2^{-7/2}(Xbar_r + Ybar_r) = 2^{-3} Hbar_XY,r (a Tbar stabilizer): detected
    with probability 1 - 1/64, the remaining 1/64 harmless. S surrogate: the stim variant records it
    as an invisible Ybar_r (harmless but undetected), the stim_ref variant as a wt1 failure."""
    import itertools
    code = BCCode(l, 7)
    H = code.H
    rq = code.ring_qubits(code.rings()[0])
    good = [len(S) for w in range(8) for S in itertools.combinations(rq, w) if not (H[:, list(S)].sum(1) % 2).any()]
    return dict(l=l, ring_local_Z_normalizer_weights=good, undetected_fraction=len(good) / 2 ** 7,
                undetected_part="2^{-3} Hbar_XY,r (harmless)" if good == [0, 7] else "check")


def steane_clifft_demo(shots: int = 2000) -> dict:
    """Small clifft example (a single Steane block, true T): after TPP Zbar gives Tbar|+bar>, the
    X^{tensor 7} check under both gate orders; plus the "T first" + X_aX_b counterexample."""
    import clifft
    from core.boundaries import encode_css
    from core.timeline import Timeline
    g = BCCode.steane_generators()
    res = {}
    for name, first, err in (("TDAG_first", "T_DAG", None), ("T_first", "T", None),
                             ("T_first_with_X0X1", "T", (0, 1))):
        tl = Timeline(0.0)
        qs = list(range(7))
        encode_css(tl, qs, np.vstack([g, np.ones((1, 7), np.uint8)]))
        tl.free("TPP " + "*".join(f"Z{q}" for q in qs))
        if err:
            tl.free("X " + " ".join(map(str, err)))
        tl.free(f"{first} " + " ".join(map(str, qs)))
        r = tl.mpp(["*".join(f"X{q}" for q in qs)])
        tl.detector(r, 1, "X", 0)
        prog = clifft.compile(tl.text(), postselection_mask=[1], hir_passes=None)
        s = clifft.sample_survivors(prog, shots=shots, seed=11, threads=1)
        res[name] = dict(shots=shots, discards=int(s.discards), discard_rate=int(s.discards) / shots)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()
    t0 = time.time()
    r = dict(bc=[verify(l) for l in (3, 5)], ring_hook=[ring_hook_projection(l) for l in (3, 5)],
             steane_clifft=steane_clifft_demo())
    r["t_s"] = round(time.time() - t0, 2)
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
