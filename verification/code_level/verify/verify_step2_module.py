#!/usr/bin/env python3
"""Second switch: recorded algebraic checks on the common stabilizer I_2 (App. C.3,
Lemma 12 and Theorem 5(ii)).

The script records values; it prints no PASS/FAIL verdict and always exits 0 unless it
crashes. tests/test_code_level.py compares its output with verify_step2_module_output.txt.
The labels R1..R8, the count 58 and the Smith normal form below are internal to this script;
the paper uses none of them (it proves Lemma 12 and Theorem 5(ii) by hand).

(1) Smith normal form over F2[x] of the 20x20 coefficient matrix M of the A-linear system
    (unknowns u_0..u_12 in BC(l,13), w_0..w_6 in BC(l,7); 6 Bell equations, 14 old-position
    equations; equations with x^{-1} multiplied by x). l-independent; invariant factors: 13 ones,
    x^2, x^2*Phi_5 (Phi_5 = 1+x+x^2+x^3+x^4), 5 zeros.
(1') Unimodular U, V over F2[x] with explicit polynomial inverses; U*M*V = D checked by plain
    matrix multiplication (independent of the elimination code).
(1'') The zero-sum triples of the basic syndromes of Table III (weight-3 errors on the rings
    (0,i), (1,i-1) of one interface with zero syndrome against the generators of Lemma 10):
    58 triples, falling into 8 triples of syndrome classes; R1..R8 name one representative
    triple of each.
(2) Cross-check for l = 1..30 by direct rank: dim I_2 = 3l + 4[5|l] (Lemma 12).
(3) psi (the support of Lemma 12: period five in the ring index, weight 16 per period) lies in
    I_2 for l = 5,10,15,20; each of R1..R8, on every interface, is detected by one of the
    translates psi, x psi, ..., x^4 psi; the weight-4 witness commutes with I_2 and has odd
    weight on ring (0,2).
"""
# GF(2)[x] polys as python ints (bit i = x^i)
def deg(p): return p.bit_length()-1
def pmul(a,b):
    r=0
    while b:
        if b&1: r^=a
        a<<=1; b>>=1
    return r
def pdivmod(a,b):
    q=0; db=deg(b)
    while a and deg(a)>=db:
        s=deg(a)-db; q|=1<<s; a^=b<<s
    return q,a
def pgcd(a,b):
    while b: a,b=b,pdivmod(a,b)[1]
    return a
X=2
# Laurent: represent x^{-1} by multiplying whole equation by x (unit)
def eqs():
    E=[]
    def ua(j):  # dict var->poly ; (ua)_j = u_j+u_{j-3}+x(u_{j-2}+u_{j-4})
        return [((j)%13,1),((j-3)%13,1),((j-2)%13,X),((j-4)%13,X)]
    def ub(j):  # u_j+u_{j+3}+x^{-1}(u_{j+2}+u_{j+4})   -> times x
        return [((j)%13,X),((j+3)%13,X),((j+2)%13,1),((j+4)%13,1)]
    def wa(j):
        return [(13+(j)%7,1),(13+(j-3)%7,1),(13+(j-2)%7,X),(13+(j-4)%7,X)]
    def wb(j):
        return [(13+(j)%7,X),(13+(j+3)%7,X),(13+(j+2)%7,1),(13+(j+4)%7,1)]
    def row(terms):
        r=[0]*20
        for v,c in terms: r[v]^=c
        return r
    for p,q in [(7,8),(9,12),(10,11)]: E.append(row(ua(p)+ua(q)))
    for p,q in [(0,3),(1,2),(4,5)]: E.append(row(ub(p)+ub(q)))
    for j in range(7): E.append(row(ua(j)+wa(j)))
    for j in range(7): E.append(row(ub(j+6)+wb(j)))
    return E
def smith(M):
    M=[r[:] for r in M]; n=len(M); m=len(M[0]); diag=[]
    t=0
    while t<min(n,m):
        # find nonzero min-degree entry in submatrix
        best=None
        for i in range(t,n):
            for j in range(t,m):
                if M[i][j] and (best is None or deg(M[i][j])<deg(M[best[0]][best[1]])): best=(i,j)
        if best is None: break
        i,j=best; M[t],M[i]=M[i],M[t]
        for r in M: r[t],r[j]=r[j],r[t]
        done=False
        while not done:
            done=True
            p=M[t][t]
            for i in range(t+1,n):
                if M[i][t]:
                    q,rem=pdivmod(M[i][t],p)
                    M[i]=[a^pmul(q,b) for a,b in zip(M[i],M[t])]
                    if rem: 
                        M[t],M[i]=M[i],M[t]; done=False; break
            if not done: continue
            p=M[t][t]
            for j in range(t+1,m):
                if M[t][j]:
                    q,rem=pdivmod(M[t][j],p)
                    for r in M: r[j]^=pmul(q,r[t])
                    if rem:
                        for r in M: r[t],r[j]=r[j],r[t]
                        done=False; break
            if not done: continue
            # divisibility of rest
            p=M[t][t]
            for i in range(t+1,n):
                for j in range(t+1,m):
                    if pdivmod(M[i][j],p)[1]:
                        M[t]=[a^b for a,b in zip(M[t],M[i])]; done=False; break
                if not done: break
        diag.append(M[t][t]); t+=1
    return diag

def smith_cert(M0):
    """Smith form with tracked unimodular U, V (and inverses): returns U, V, Uinv, Vinv, D."""
    n = len(M0); m = len(M0[0])
    M = [r[:] for r in M0]
    I = lambda k: [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    U, Ui, V, Vi = I(n), I(n), I(m), I(m)
    def radd(i, t, q):  # row_i += q*row_t
        M[i] = [a ^ pmul(q, b) for a, b in zip(M[i], M[t])]
        U[i] = [a ^ pmul(q, b) for a, b in zip(U[i], U[t])]
        for r in Ui: r[t] ^= pmul(q, r[i])
    def rswap(i, t):
        M[i], M[t] = M[t], M[i]; U[i], U[t] = U[t], U[i]
        for r in Ui: r[i], r[t] = r[t], r[i]
    def cadd(j, t, q):  # col_j += q*col_t
        for r in M: r[j] ^= pmul(q, r[t])
        for r in V: r[j] ^= pmul(q, r[t])
        Vi[t] = [a ^ pmul(q, b) for a, b in zip(Vi[t], Vi[j])]
    def cswap(j, t):
        for r in M: r[j], r[t] = r[t], r[j]
        for r in V: r[j], r[t] = r[t], r[j]
        Vi[j], Vi[t] = Vi[t], Vi[j]
    t = 0
    while t < min(n, m):
        best = None
        for i in range(t, n):
            for j in range(t, m):
                if M[i][j] and (best is None or deg(M[i][j]) < deg(M[best[0]][best[1]])): best = (i, j)
        if best is None: break
        rswap(t, best[0]); cswap(t, best[1])
        while True:
            p = M[t][t]; again = False
            for i in range(t + 1, n):
                if M[i][t]:
                    q, rem = pdivmod(M[i][t], p); radd(i, t, q)
                    if rem: rswap(t, i); again = True; break
            if again: continue
            for j in range(t + 1, m):
                if M[t][j]:
                    q, rem = pdivmod(M[t][j], p); cadd(j, t, q)
                    if rem: cswap(t, j); again = True; break
            if again: continue
            bad = next(((i, j) for i in range(t + 1, n) for j in range(t + 1, m)
                        if pdivmod(M[i][j], p)[1]), None)
            if bad: radd(t, bad[0], 1); continue
            break
        t += 1
    return U, V, Ui, Vi, M
def mmul(A, B):
    return [[__import__('functools').reduce(lambda s, k: s ^ pmul(A[i][k], B[k][j]), range(len(B)), 0)
             for j in range(len(B[0]))] for i in range(len(A))]
def fmt(p):
    return '+'.join(('x^%d'%i if i>1 else ('x' if i==1 else '1')) for i in range(deg(p),-1,-1) if p>>i&1)

def rank(rows):
    piv = {}; r = 0
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; r += 1; break
    return r
def build(l):
    m=13; n=l*m
    idx=lambda beta,i,j: beta*n+(i%l)*m+(j%m)
    a=[(0,0),(0,3),(1,2),(1,4)]
    H=[]
    for r in range(l):
        for k in range(13):
            v=0
            for e,f in a: v^=1<<idx(0,r+e,k+f)
            for e,f in a: v^=1<<idx(1,r-e,k-f)
            H.append(v)
    G=[]
    off={0:0,1:6}
    for r in range(l):
        for k in range(7):
            v=0
            for e,f in a: v^=1<<idx(0,r+e,(k+f)%7+off[0])
            for e,f in a: v^=1<<idx(1,r-e,(k-f)%7+off[1])
            G.append(v)
    bell={0:[(7,8),(9,12),(10,11)],1:[(0,3),(1,2),(4,5)]}
    for beta in (0,1):
        for i in range(l):
            for p,q in bell[beta]: G.append((1<<idx(beta,i,p))|(1<<idx(beta,i,q)))
    return H,G,idx
def intersection(H,G):
    rows=[(h,1<<k) for k,h in enumerate(H)]+[(g,0) for g in G]
    piv={}; out=[]
    for v,c in rows:
        while v:
            h=v.bit_length()-1
            if h in piv: pv,pc=piv[h]; v^=pv; c^=pc
            else: piv[h]=(v,c); break
        if not v: out.append(c)
    vecs=[]
    for c in out:
        s=0;k=0
        while c:
            if c&1: s^=H[k]
            c>>=1;k+=1
        vecs.append(s)
    return vecs

def span_basis(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; break
    return list(piv.values())

A_TERMS = [(0, 0), (0, 3), (1, 2), (1, 4)]
PSI = {0: {0: [1, 2], 1: [0, 3], 3: [1, 3], 4: [0, 2]}, 1: {0: [9, 12], 1: [10, 11], 2: [10, 12], 3: [9, 11]}}
REPS = {'R1': [(0, 0), (0, 2), (1, 0)], 'R2': [(0, 1), (0, 4), (0, 6)], 'R3': [(0, 2), (0, 7), (1, 9)],
        'R4': [(0, 3), (0, 4), (1, 0)], 'R5': [(0, 3), (1, 4), (1, 10)], 'R6': [(0, 6), (1, 1), (1, 9)],
        'R7': [(0, 6), (1, 10), (1, 12)], 'R8': [(1, 0), (1, 1), (1, 11)]}
WITNESS = [(0, 1, 0), (0, 1, 7), (0, 2, 2), (1, 1, 11)]

T0 = "010010 110010 100001 011111 101100 101100 011110 101010 101010 011110 101100 101100 011110".split()
T1 = "011110 101010 101010 011110 101100 101100 011110 101010 101010 011001 010111 110100 100100".split()
def triples_from_table():
    """Zero-sum triples of the basic syndromes (Table III) on rings (0,i),(1,i-1): half 0 read (c_0, c_-1),
    half 1 read (c_+1, c_0) at slices (i, i-1). Returns the triples and their class triples."""
    import itertools
    def v(b, j):
        s = (T0 if b == 0 else T1)[j]; a, c = int(s[:3], 2), int(s[3:], 2)
        return (a, c) if b == 0 else (c, a)
    Q = [(b, j) for b in (0, 1) for j in range(13)]
    tr = [t for t in itertools.combinations(Q, 3)
          if all(not (v(*t[0])[k] ^ v(*t[1])[k] ^ v(*t[2])[k]) for k in (0, 1))]
    key = lambda t: tuple(sorted((b, (T0 if b == 0 else T1)[j]) for b, j in t))
    return tr, {key(t) for t in tr}, {key(r) for r in REPS.values()}
par = lambda v: bin(v).count('1') & 1

def main():
    d = smith(eqs())
    print("(1) Smith invariant factors (nonzero):", [fmt(p) for p in d], "rank", len(d), "of 20")
    M = eqs(); U, V, Ui, Vi, D = smith_cert(M)
    eye = [[1 if i == j else 0 for j in range(20)] for i in range(20)]
    diag_ok = all(D[i][j] == 0 for i in range(20) for j in range(20) if i != j)
    print("(1') U*M*V == D", mmul(mmul(U, M), V) == D, "; D diagonal", diag_ok,
          "; U*Uinv == I", mmul(U, Ui) == eye, "; V*Vinv == I", mmul(V, Vi) == eye,
          "; diag(D) =", [fmt(D[i][i]) if D[i][i] else '0' for i in range(20)])
    ok = all(rank(H) + rank(G) - rank(H + G) == 3 * l + (4 if l % 5 == 0 else 0)
             for l in range(1, 31) for H, G, _ in [build(l)])
    tr, keys, repkeys = triples_from_table()
    print("(1'') Table III zero-sum triples:", len(tr), "; class triples", len(keys), "; equal to R1..R8", keys == repkeys)
    print("(2) dim I_2 = 3l + 4[5|l] for l = 1..30:", ok)
    for l in (5, 10, 15, 20):
        H, G, idx = build(l)
        I = span_basis(intersection(H, G))
        psis = []
        for s in range(5):
            v = 0
            for beta in (0, 1):
                for t, js in PSI[beta].items():
                    for k in range(l // 5):
                        for j in js: v ^= 1 << idx(beta, t + s + 5 * k, j)
            psis.append(v)
        in_I = rank(I + psis) == len(I)
        und = [(n, i) for n, q in REPS.items() for i in range(l)
               if not any(par(sum(1 << (idx(0, i, j) if h == 0 else idx(1, i - 1, j)) for h, j in q) & t) for t in psis)]
        e = sum(1 << idx(*q) for q in WITNESS)
        print(f"(3) l={l}: psi in I_2 {in_I}; undetected triples {len(und)}; witness commutes with I_2",
              not any(par(e & v) for v in I))

if __name__ == "__main__":
    main()
