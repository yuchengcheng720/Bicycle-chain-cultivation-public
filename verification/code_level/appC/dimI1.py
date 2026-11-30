"""First switch: dim I_1 = 3l for l = 1..30 (Lemma 8, App. C.2), with I_1 the common stabilizer of BC(l,7) and the loaded Steane codes."""
# dim I_1 = rank H + rank G1 - rank [H;G1], bitset GF(2)
def rank(rows):
    piv={}
    r=0
    for v in rows:
        while v:
            h=v.bit_length()-1
            if h in piv: v^=piv[h]
            else: piv[h]=v; r+=1; break
    return r
def run(l,m=7):
    n=l*m
    idx=lambda beta,i,j: beta*n+(i%l)*m+(j%m)
    a=[(0,0),(0,3),(1,2),(1,4)]          # x^e y^f
    b=[((-e)%l,(-f)%m) for e,f in a]
    H=[]
    for r in range(l):
        for k in range(m):
            v=0
            for e,f in a: v|=0; v^=1<<idx(0,r+e,k+f)
            for e,f in b: v^=1<<idx(1,r+e,k+f)
            H.append(v)
    S=[0,2,3,4]
    G=[]
    for beta in (0,1):
        for i in range(l):
            for t in range(3):
                v=0
                for j in S: v^=1<<idx(beta,i,j+t)
                G.append(v)
    rH,rG,rHG=rank(H),rank(G),rank(H+G)
    return rH+rG-rHG
bad=[l for l in range(1,31) if run(l)!=3*l]
print("l=1..30 dim I1 == 3l except:", bad)
print("dim I1 at l = 1, 2, 3, 5, 10:", [run(l) for l in (1, 2, 3, 5, 10)])
if bad:
    raise SystemExit(1)
