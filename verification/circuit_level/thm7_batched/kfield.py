# m = 13: R = F2[y]/(y^13-1) = F2 (+) K with K = F2[y]/Phi_13 = F_4096 and zeta = y.
# Conjugation y -> y^-1 is the Frobenius^6 (2^6 = -1 mod 13). A ring element f maps
# to (pi(f), f(zeta)); w0(z) = weight of the even-weight lift, w1 = 13 - w0,
# w*(z) = min. Used by c_test8.py to build the weight-8 counterexample.
import numpy as np, itertools
M = 13
PHI = (1 << 13) - 1                      # Phi_13 = 1+y+...+y^12 (bits 0..12)
def red(a):                              # polynomial mod Phi_13
    for d in range(a.bit_length() - 1, 11, -1):
        if a >> d & 1: a ^= PHI << (d - 12)
    return a
def mul(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1; b >>= 1
    return red(r)
def pw(a, e):
    r = 1
    while e:
        if e & 1: r = mul(r, a)
        a = mul(a, a); e >>= 1
    return r
def conj(a): return pw(a, 64)
def ev(bits):                            # 13-bit polynomial -> (pi, z)
    return bin(bits).count('1') & 1, red(bits)
Z = [pw(2, j) for j in range(M)]         # zeta^j (2 = the polynomial y)
# w0: even-weight 13-bit vectors -> z is a bijection
w0 = np.full(4096, -1)
for v in range(1 << 13):
    if bin(v).count('1') % 2 == 0:
        w0[red(v)] = bin(v).count('1')
assert (w0 >= 0).all()
ws = np.minimum(w0, 13 - w0); ws[0] = 0
inv = {a: pw(a, 4094) for a in range(1, 4096)}
if __name__ == '__main__':
    rng = np.random.default_rng(1)
    # 1) inner product formula <f,g> = pi_f pi_g + Tr(z_f conj(z_g))
    def tr(a):
        s, x = 0, a
        for _ in range(12): s ^= x; x = mul(x, x)
        assert s in (0, 1); return s
    for _ in range(300):
        f, g = int(rng.integers(1 << 13)), int(rng.integers(1 << 13))
        pf, zf = ev(f); pg, zg = ev(g)
        assert bin(f & g).count('1') % 2 == (pf * pg) ^ tr(mul(zf, conj(zg)))
    print("inner product formula OK; conj(zeta) = zeta^-1:", conj(Z[1]) == Z[12])
    al = ev(1 | 1 << 3)[1]; be = ev(1 << 2 | 1 << 4)[1]
    print("alpha=1+zeta^3 w*:", ws[al], " beta=zeta^2+zeta^4 w*:", ws[be])
    print("alpha/alpha_bar in mu:", mul(al, inv[conj(al)]) in Z,
          " beta/beta_bar in mu:", mul(be, inv[conj(be)]) in Z,
          " alpha/beta in mu:", mul(al, inv[be]) in Z)
    r = mul(al, inv[be])
    print("w*(alpha/beta) =", ws[r], " w*(beta/alpha) =", ws[inv[r]],
          " N(alpha)!=N(beta):", mul(al, conj(al)) != mul(be, conj(be)))
    print("w* distribution:", {k: int((ws[1:] == k).sum()) for k in range(1, 7)})
