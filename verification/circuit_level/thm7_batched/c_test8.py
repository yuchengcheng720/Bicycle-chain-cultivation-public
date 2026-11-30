"""(c) Weight-8 error without realignment (App. G.3, paragraph "Without realignment"):
builds a weight-8 support E over F_4096 (kfield), one qubit on each of eight rings,
compares it with the explicit 8-entry list in explicit_list() below (written out
independently from the same construction), then checks E against the binary
intersection S for the realignment sigma = 1 and sigma = 2 (the script's k), l1 = 5,
l2 = 2..6: at sigma = 1, S*E = 0 while the ring projection Pi*E != 0 (a harmful
undetectable error of weight 8); at sigma = 2, S*E != 0 (the same error is detected).
This checks one weight-8 error; it does not compute the switching distance.
Exits 1 if any of these checks fails. Usage: python c_test8.py"""
import contextlib, io, sys
import numpy as np
import gridlib as gl
with contextlib.redirect_stdout(io.StringIO()):
    from kfield import ev, conj, mul, inv, Z as ZETA

al = ev(1 | 1 << 3)[1]; be = ev(1 << 2 | 1 << 4)[1]


def win(l, i):  # the four rings of window i and their coefficients
    return {i: al, (i + 1) % l: be, l + i: conj(al), l + (i - 1) % l: conj(be)}


def conf8(l1, l2):
    g1, g2 = win(l1, 0), win(l2, 0)
    Qa, Qb = [0, l1], [1, 2 * l1 - 1]
    Pa, Pb = [0, l2], [1, 2 * l2 - 1]
    c = inv[mul(al, be)]
    out = []
    for rows, cols_ in ((Qa, Pb), (Qb, Pa)):
        for p in rows:
            for q in cols_:
                out.append((p, q, ZETA.index(mul(c, mul(g1[p], g2[q])))))
    return out


def explicit_list(l1, l2):
    """The explicit list (ring positions and intra-ring offsets):
    (a0,a1,0) (a0,b_-1,7) (b0,a1,10) (b0,b_-1,4) (a1,a0,0) (a1,b0,10) (b4,a0,7) (b4,b0,4)
    with b1: a_i = i, b_i = l1+i; b2: a_i = i, b_i = l2+i (b_-1 = b_{l2-1})."""
    a1_, b1_ = (lambda i: i), (lambda i: l1 + i % l1)
    a2_, b2_ = (lambda i: i), (lambda i: l2 + i % l2)
    return [(a1_(0), a2_(1), 0), (a1_(0), b2_(-1), 7), (b1_(0), a2_(1), 10), (b1_(0), b2_(-1), 4),
            (a1_(1), a2_(0), 0), (a1_(1), b2_(0), 10), (b1_(4), a2_(0), 7), (b1_(4), b2_(0), 4)]


res = {}
for l2 in (2, 3, 4, 5, 6):
    cf = conf8(5, l2)
    row = dict(field_conf=cf, matches_explicit_list=sorted(cf) == sorted(explicit_list(5, l2)))
    for k in (1, 2):
        G = gl.build(13, 5, l2, k)
        E = np.zeros(G["n"], np.uint8)
        for b1, b2, j in cf: E[G["qi"](b1, b2, j)] ^= 1
        Pi = G["R"].astype(int) @ E % 2
        row[f"k{k}"] = dict(weight=int(E.sum()), SE_zero=not (G["S"].astype(int) @ E % 2).any(),
                            SE_weight=int((G["S"].astype(int) @ E % 2).sum()), Pi_nonzero=bool(Pi.any()), Pi_weight=int(Pi.sum()))
    res[str(l2)] = row
    print(l2, row, flush=True)
print(gl.dump("c_test8.json", dict(results=res)))
ok = all(r["matches_explicit_list"] and r["k1"]["weight"] == 8 and r["k1"]["SE_zero"]
         and r["k1"]["Pi_nonzero"] and not r["k2"]["SE_zero"] for r in res.values())
if not ok:
    sys.exit("c_test8: FAIL")
