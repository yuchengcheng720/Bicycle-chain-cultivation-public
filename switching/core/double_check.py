"""Route 2's BC(ℓ,7) segment: first-round stabilizer-sign feedforward (gauge fixing) + the global transversal
H_XY double check.

Default: the section-8 three-cat-tree CATM3_Z (check="catm3z"). Sections 2–6 (the generalized Gidney d=3 cat
check's tree + partner and its flags, the two-sandwich variants) are not used by the formal batches.

1. Sign feedforward (R1)
  BC7 first-round outcomes not spanned by the first-layer anchor I₁ are random. Before the check's transversal
  gate layer, all stabilizer signs must be made +1 (checks/hxy_logical.py (iv): with a Z-stabilizer sign of −1
  the check fails under a true T). Method:
    V = {s : D1·s = 0} (the first-round syndromes possible at p = 0); take a "minimum-weight basis" of V:
    enumerate pure errors e by ascending weight (even overlap with every ring ⇔ commutes with all ring
    logicals Z̄_r/X̄_r, does not touch logical information); whenever its syndrome H·e is linearly independent
    within V, accept it as a gauge generator g (representative e_g). s = Σ_g a_g(s)·H·e_g, with a_g a parity of
    some first-round records (the dual basis on the info set P).
    Corrections X^{Σ a_g e_g} (from the Z-check records, kills the Z-stabilizer signs) and Z^{Σ a_g e_g} (from
    the X-check records).
  In the circuit, expanded per record: record c ∈ P flipped → X^{E_c} on data (E_c = Σ_{g∋c} e_g), written as
  noiseless classically controlled Paulis `CX rec[-k] q …` / `CZ rec[-k] q …`, taking no time step
  (physically = frame tracking + commuting T/T† on the frame bit, no extra gates).
  A measurement error on a first-round record c ∈ P → a wrong correction X^{E_c} (a high-weight data error);
  every column of D1 is nonzero, so such an event is simultaneously detected by I₁.

2. double check (T layer → partner CX → CX tree collecting X parities → root MX → root RX → tree in reverse →
  partner CX → T† layer ∥ partner MX)
  Check operator: the data first get T (S in the stim surrogate version), then X parities are measured, i.e.
  ∏_q T†X_qT = ∏_q (X_q − Y_q)/√2, which on the code space equals ∏_r H̄_XY,r (per-ring logical
  (X̄_r+Ȳ_r)/√2, overall sign +1, machine-checked in checks/hxy_logical.py). The input per ring is T̄|+̄>
  (TPP Z̄), exactly its +1 eigenstate. Note: Gidney's circuit does S_DAG/T_DAG first and then measures
  ∏(X+Y)/√2 = ∏_r (X̄_r−Ȳ_r)/√2, which is not an eigenstate of T̄|+̄> (clifft measured 50% discards on Steane
  blocks; under the S surrogate it is instead "deterministic" because the number of rings is even — the S
  surrogate cannot see this sign). Hence this circuit's gate order is T first, T† last (S first, S_DAG last in
  the S-surrogate version).
  Structure (Gidney's make_chunk_d3_double_cat_check generalized to n = 14ℓ data):
    · tree nodes = one representative per data qubit; internal nodes hold the data qubit itself (its partner
      stays outside the tree as a flag), leaves hold that data qubit's partner (the data itself does not enter
      the tree), plus one partner-less data qubit as a leaf (like Gidney's #10). Root = node 0 (a data qubit;
      the final MX of its partner plus the root MX = the second check). Number of partners = n − 1.
    · forward tree: CX(parent → child) (parent controls), a binomial tree (step t: node i ≡ 2^{t−1} (mod 2^t)
      attaches to i − 2^{t−1}).
      tree="flat": all n nodes in one binomial tree in ring order (depth ⌈log2 n⌉);
      tree="ring" : 7 nodes per ring in one binomial tree (depth 3), then the 2ℓ ring roots joined into one
                    binomial tree (depth ⌈log2 2ℓ⌉); this way the data set spread by any X hook = a union of
                    whole rings ∪ a sub-tree inside one ring (a whole-ring X hook is detected 63/64 under a
                    true T, the remaining component = 2^{-3} H̄_XY,r, harmless to that ring's T̄,
                    checks/hxy_logical (v); note that a single ring's ∏T†XT is not a unitary H̄_XY,r on the
                    code space, so rings cannot be measured individually — the S surrogate cannot see this
                    either).
  Step table (≤ 1 operation per qubit per step; h = tree depth):
    c1  data T (post-gate DEP1) ∥ partner RX            c2  CX(partner → data)
    f1..fh  forward tree                                 m   root MX (= the first check)
    r   root RX (not synchronized with the measurement)  b1..bh  tree in reverse
    c3  CX(partner → data)                              c4  data T† ∥ partner MX ∥ external parallel slot
                                                            (Bell a-bit RX, b-bit R)
  2h + 6 steps in total; idling is added automatically by Timeline. This is schedule="sync".
3. JIT schedule (schedule="jit", optional; jit_schedule)
  Same tree, per-qubit operation order unchanged (operations on different qubits commute, so the ideal circuit
  is operator-by-operator equivalent), only moved in time:
    · tree layer numbers become "join as late as possible" (alap_layers: subtrees take the parent's layer −1,
      −2, … in descending required depth), bare takes the earliest-joining leaf;
    · every partner does RX two steps before its node first enters the tree, cxA1 one step before, cxA2 one
      step after its last exit, MX one step later still; the data T is synchronized with that partner's RX and
      T† with its MX (bare's T/T† hug its tree operations);
    · head slot: data whose T must happen at check step 0 go into the BC7 measurement step — only data not
      touched by the X feedforward (T cannot cross an X frame); jit_ring_perm swaps those positions to rings
      entirely outside the feedforward support (ℓ=5 has 5 such rings, 3 needed); if not enough, F0 = 2 (ℓ=3);
    · tail slot: the last batch of T† and the partner MX merge into the BC13 round-1 reset step (the BC(ℓ,7)
      data are idle in that step anyway); Bell a/b resets go into the body's last step;
    · body B = F0 + 2h + 3 steps (ℓ=5: 18 steps, sync 20); detector definitions and counts unchanged (layer 2
      is emitted after the BC13 first round).
4. Dual-accumulator pipeline (schedule="pipe", the default of the non-default variants — retention ≈ 1.86×
  jit, at the cost of a 2.7× larger weight-4 logical probability P4 (checks/route2_verify task e3) and a 1.38×
  larger check miss coefficient c′ (task e4); plan_pipe)
  sync/jit's root is a data qubit: after the root MX it must be RX'd and the whole tree reversed (the reversal
  = the second collection), so any subtree can only be dismantled after the root RX; body ≥ 2h + 4 steps (18
  for ℓ=5). pipe hands the two collections to two accumulators and staggers the subtrees on a "conveyor":
    · r1 = a fresh ancilla, r2 = the qubit in the last position of the partner number segment (RX → absorb
      subtree roots one by one → MX; detector r1 = the first check, r2 ⊕ r1 = the second check). The first
      "subtree" is the data qubit d0 itself: step 2 CX(r1→d0), step 3 CX(r2→d0); d0 needs no dismantling, no
      flag.
      d0 must enter r1 and r2 separately as data: if it were first copied to r2 and then handed over by r2 to
      r1, a Z on r2 before the handover would flip both checks without touching data, giving a weight-1 miss
      E+1 = 10 (one per ring) in route2_verify task e4.
    · the remaining data are split into subtrees (in-ring binomial trees / whole-ring ring-root binomial
      trees, see _pipe_shape); subtree i feeds r1 at step s_i and r2 at step s_i + 1 (s_i = 3, 4, …, one per
      step); right after feeding it is mirrored back per (s_i, s_i+1), partner cxA2, MX (with CX in the X
      basis, CX(r→c) does not change c's value, so a fed subtree can be dismantled at once); forward layers
      join as late as possible (alap_layers), partner/data T rules as in jit.
    · subtree sequence = [ring a split into 1+2+4 blocks (d0 = the 1-block)] + the middle whole-ring W(k)
      sequence + [optional: ring b split into 4+2+1]; pipe_config exhausts this family, taking the shortest
      body B, then the fewest partner/flag idles (rings touched by the X feedforward cannot do T in the head
      slot, so rings that must join at layer 2 use only feedforward-free rings). ℓ=5: B = 14 (jit 18); ℓ=3:
      B = 13 (jit 17).
    · hooks: an X on r1/r2 spreads to all subtrees fed afterwards (a suffix); an X within a subtree spreads
      within that subtree; the suffix = a union of whole rings ∪ (part of at most one split ring), same class
      as the ring tree.
  Detector count and partner count as in jit (r1 takes the root MX's position; r2 is d0's partner).
Schedule summary: sync (section 2) / jit (section 3) pair only with check="single" and the sync variants of
  sections 5–6 below; pipe (section 4) pairs only with "single". build_route2 defaults to check="catm3z"
  (section 8, which carries its own schedule and uses no schedule/tree); sections 2–6 are not used by the
  formal batches and must be requested explicitly (check="single" etc.; schedule default None ⇒ pipe).
5. Two sequential sandwich checks (check="seq2"/"seq2b"; not competitive, not used by the formal batches;
  check="single" is sections 1–4 above)
  Motivation: true-T magna sampling showed that an X fault inside one sandwich (and tree hooks) passes through
  T† into a coherent X/Y superposition — alone it is harmless at fractional weight, but one more fault yields
  "accepted yet misread". Method: two complete sandwiches check one after the other.
    · seq2 (plan a): each sandwich = data T → data CX tree (same ring/flat tree, all nodes data, no partners)
      forward → CX(new root → tree-root data) → tree reverse (first reverse layer ∥ root MX) → data T†. The
      root = a fresh ancilla (RX in the last forward layer, one step before first use); the second sandwich
      uses another fresh root. Only root parities are measured, one check detector per sandwich (⊕ m0, as in
      the current one). sync schedule: 2h + 3 steps per sandwich.
    · seq2b (plan b): each sandwich is exactly the current sync double_check (root + partners); the second
      sandwich uses a fresh set of partners.
    · check_merge="none" (default): between the two sandwiches T† is still emitted (last step of sandwich 1)
      and T (first step of sandwich 2); "merge": T†·T cancels, no gate emitted (Gidney's
      make_chunk_d3_double_cat_check shares one S_DAG…S sandwich between the two readings, i.e. the merged
      form); the steps remain (seq2 drops the two steps outright; seq2b keeps them for the partner RX/MX).
  Only the sync schedule (schedule="sync") is implemented.
6. sync Z flags (check="zflag"; ZFlagPlan / plan_zflags)
  Chan et al. arXiv:2609.17706 §6 style: on the sync single-sandwich tree, one |0⟩ flag per "parent → internal
  child" edge, with CX(rep→f) on both edge endpoints before the tree and again after the reverse tree (merged
  into tree layers or extra layers before/after); M f is merged into the cxA2 step. Only schedule="sync" is
  implemented.
  sync zflag, like seq2/seq2b, is not used by the formal batches.
7. The bad-pair table PIPE_ZFLAG_AVOID (ℓ=5 data pairs whose Z_u Z_v error plus two single faults is a
  weight-3 malignancy; see its comment), used by section 8's pairing.
Detectors (layer 2): basis X: index 0 = the root MX (the stim_ref version additionally XORs the input-side
  noiseless ∏Ȳ reference m0; pipe: r1); index 1.. = each partner's MX (the root's partner additionally XORs
  the root MX = the second check; pipe: r2 ⊕ r1).
Flag detectors (check="zflag"): basis Z, one per flag M (fault-free value 0), indices continue after
  the partners (= 1 + number of partners onward), same layer 2, hard postselection
  (emit_zflag_detectors).
8. Three cat trees CATM3_Z (check="catm3z", the route-2 default; plan_cat / CatPlan /
  emit_cat_detectors)
  Specification: only the CATM3_Z parameter set of the cat-tree construction is implemented. It measures 𝒜 = ∏H̄_XY three times (three cat-accumulator trees A, B, C); the
  check body is 4 steps, 365 qubits (ℓ=5):
    · feeding data: each pair (f, g) (f = untouched by the X feedforward, T in the head slot; g = the rest, T
      at step 1; pairing avoids PIPE_ZFLAG_AVOID) occupies one worker per tree, CX(worker → data), roles
      spread0 (P: f@1, g@2; Q: g@3, f@4; R: f@3, g@4; pair i takes (x+i) mod 3 on tree x); each worker's two
      feeds are adjacent, zero idle; after a data qubit's last feed it goes straight to the tail slot (= BC13
      round-1 reset step) T†.
    · cat preparation: root RX, fresh qubit R (one step before first use), CX(member → fresh qubit); reverse
      greedy doubling on demand (_cat_prep); each worker enters the cat exactly one step before its first
      feed; everything fits into the BC7 round's CX layers 4–8 and the head slot (actual t = −5..0, touching
      only cat qubits).
    · merge back-calculation: after CX(parent → child) the child's MZ = Z_cZ_p (a cat stabilizer,
      deterministic) ⇒ 102 Z-type layer-2 detectors watching all X hooks and the cats; pairing chosen by cuts
      (_cat_merge), so that every preparation hook set with |S| ≥ 2 is cut ≥ 2. The root MX = X^{⊗cat}·X_all
      (data) reads out 𝒜. The merge and the root MX move into the BC13 first round's reset/CX/measurement
      steps (touching only cat qubits). No flags, no X frame, and no classical feedforward inside the check
      itself (only the BC7 X feedforward remains).
    · detectors: root combinations A, B⊕A, C⊕B (basis X) + 102 MZ (basis Z), 105 in total, all recorded in
      layer 2 (hard postselection).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .codes import BCCode, bc_code, gf2
from .rounds import SyndromeLayout
from .timeline import Timeline

TREES = ("ring", "flat")
LAYERINGS = ("asap", "alap")
SCHEDULES = ("sync", "jit", "pipe")
# check structures: the three-cat-tree CATM3_Z (current default) / single sandwich / two sandwiches (a: root
# only) / two sandwiches (b: root + partner) / Chan-style Z-flag single sandwich (sync).
# "zflag2" (the paired Z-flag ring on pipe) is not accepted (see section 7).
CHECKS = ("catm3z", "single", "seq2", "seq2b", "zflag")
MERGES = ("none", "merge")                # T†·T between the two sandwiches: emitted / cancelled


# ==================================================================================================
# 1. Sign feedforward
# ==================================================================================================

@dataclass
class GaugeFix:
    """The linear rules of the first-round sign feedforward (one set for the X and Z check types; the
    self-dual CSS code has the same support)."""
    gens: list[list[int]]              # minimum-weight pure-error representatives of the gauge generators (in-code bit indices)
    gen_syndromes: np.ndarray          # each generator's syndrome H·e_g (rows)
    pivots: list[int]                  # info set P (check numbers)
    rec_fix: dict[int, list[int]]      # record c ∈ P → the data to flip (in-code indices) when that record is 1; E_c = Σ_{g∋c} e_g
    gen_records: list[list[int]]       # generator g's coefficient a_g = XOR of these check records

    def correction(self, s: np.ndarray) -> np.ndarray:
        """Given the first-round syndrome s (∈ V), return the correction's data support (0/1 vector, in-code
        indices)."""
        n = max((q for e in self.gens for q in e), default=-1) + 1
        v = np.zeros(n, np.uint8)
        for c, qs in self.rec_fix.items():
            if s[c]:
                v[qs] ^= 1
        return v


def _pure_errors(code: BCCode, max_weight: int):
    """Generate, by ascending weight, the data subsets with even overlap with every ring (commuting with all
    ring logicals): weights 2, 4, 6… (an even number within single rings × a number of rings)."""
    rings = [code.ring_qubits(d) for d in code.rings()]
    rel = {w: [list(c) for c in itertools.combinations(range(7), w)] for w in (2, 4, 6)}   # even in-ring subsets (in-ring positions)
    nr = len(rings)
    for W in range(2, max_weight + 1, 2):
        # W decomposed into even in-ring blocks: parts is a non-increasing sequence of even numbers
        def parts(rem, mx):
            if rem == 0:
                yield []
                return
            for x in (6, 4, 2):
                if x <= rem and x <= mx:
                    for rest in parts(rem - x, x):
                        yield [x] + rest
        for pt in parts(W, 6):
            for rs in itertools.permutations(range(nr), len(pt)):
                # deduplicate equal-weight blocks ordered by ring number
                ok = all(not (pt[i] == pt[i + 1] and rs[i] > rs[i + 1]) for i in range(len(pt) - 1))
                if not ok:
                    continue
                for combo in itertools.product(*[rel[w] for w in pt]):
                    yield W, [rings[r][j] for r, js in zip(rs, combo) for j in js]


def gauge_fix(code: BCCode, D1: np.ndarray, max_weight: int = 6) -> GaugeFix:
    """Minimum-weight gauge basis (matroid-greedy: pure errors by ascending weight; accept whenever the
    syndrome lies in V and is linearly independent of the accepted ones) + the dual records on the info set."""
    H = code.H
    nchk = H.shape[0]
    V = gf2.nullspace(D1)                      # rows: a basis of V (D1·s = 0)
    dimV = V.shape[0]
    D1i = D1.astype(np.int64)
    gens, syn = [], []
    basis = np.zeros((0, nchk), np.uint8)
    for W, qs in _pure_errors(code, max_weight):
        s = H[:, qs].sum(1) % 2
        if not s.any() or (D1i @ s % 2).any():
            continue
        cand = np.vstack([basis, s[None, :].astype(np.uint8)])
        if gf2.rank(cand) > basis.shape[0]:
            basis = cand
            gens.append(sorted(qs))
            syn.append(s.astype(np.uint8))
            if len(gens) == dimV:
                break
    if len(gens) != dimV:
        raise RuntimeError(f"pure errors of weight ≤ {max_weight} do not span V ({len(gens)}/{dimV})")
    B = np.array(syn, np.uint8)                # dimV × nchk
    _, piv = gf2.rref(B)
    piv = list(piv)
    BP = B[:, piv]                             # s_P = a · BP  ⇒  a = s_P · BP^{-1}
    inv = _gf2_inv(BP)
    gen_records = [[piv[i] for i in range(dimV) if inv[i, g]] for g in range(dimV)]
    rec_fix = {}
    for i, c in enumerate(piv):
        v = np.zeros(code.n, np.uint8)
        for g in range(dimV):
            if inv[i, g]:
                v[gens[g]] ^= 1
        rec_fix[c] = [int(q) for q in np.nonzero(v)[0]]
    gf = GaugeFix(gens, B, piv, rec_fix, gen_records)
    # self-check: every basis vector s of V is corrected to zero syndrome, and the correction has even
    # overlap with every ring
    Rm = bc_code.ring_matrix(code.l, code.m)
    for s in V:
        e = gf.correction(s)
        e = np.concatenate([e, np.zeros(code.n - len(e), np.uint8)])
        assert np.array_equal(H.astype(np.int64) @ e % 2, s), "feedforward correction syndrome mismatch"
        assert not (Rm.astype(np.int64) @ e % 2).any(), "feedforward correction touched ring logicals"
    return gf


def _gf2_inv(M: np.ndarray) -> np.ndarray:
    k = M.shape[0]
    A = np.concatenate([M.astype(np.uint8) % 2, np.eye(k, dtype=np.uint8)], axis=1)
    r = 0
    for c in range(k):
        p = next((i for i in range(r, k) if A[i, c]), None)
        if p is None:
            raise ValueError("singular")
        A[[r, p]] = A[[p, r]]
        for i in range(k):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return A[:, k:]


def emit_feedforward(tl: Timeline, lay: SyndromeLayout, gf: GaugeFix, recs: dict) -> int:
    """Emit the noiseless classically controlled Paulis at the current position: Z-check records → CX rec q
    (X corrections), X-check records → CZ rec q (Z corrections). Returns the number of controlled Paulis
    emitted."""
    now = tl.num_measurements
    count = 0
    for typ, gate in (("Z", "CX"), ("X", "CZ")):
        for c in gf.pivots:
            qs = gf.rec_fix[c]
            if not qs:
                continue
            k = recs[typ][c] - now
            tl.free(f"{gate} " + " ".join(f"rec[{k}] {lay.data[q]}" for q in qs))
            count += len(qs)
    return count


# ==================================================================================================
# 2. double check
# ==================================================================================================

def binomial_steps(nodes: list[int]) -> list[list[tuple[int, int]]]:
    """Forward steps of the binomial tree rooted at nodes[0]: step t pairs (nodes[i − 2^{t−1}] → nodes[i]),
    i ≡ 2^{t−1} (mod 2^t)."""
    N = len(nodes)
    h = max(0, (N - 1).bit_length())
    out = []
    for t in range(1, h + 1):
        half = 1 << (t - 1)
        out.append([(nodes[i - half], nodes[i]) for i in range(half, N, 1 << t)])
    return out


def alap_layers(root: int, steps: list[list[tuple[int, int]]]) -> dict[int, int]:
    """"Join as late as possible" layer numbers of the same tree (parent-child relations taken from steps):
    the root gets h+1; each node's children take the parent's layer −1, −2, … in descending required depth
    (the deepest subtree takes the latest layer), recursively. Required depth req(v) = max_i (req(c_i) + i),
    leaves = 1.
    CXs sharing a control commute pairwise and the child-before-parent order is unchanged, so the ideal
    circuit is operator-by-operator equivalent to the asap layering; only the idle positions shrink."""
    h = len(steps)
    children: dict[int, list[int]] = {}
    for st in steps:
        for a, b in st:
            children.setdefault(a, []).append(b)
    req: dict[int, int] = {}

    def rq(v):
        cs = children.get(v, [])
        rs = sorted((rq(c) for c in cs), reverse=True)
        req[v] = max([1] + [r + i + 1 for i, r in enumerate(rs)])
        return req[v]

    assert rq(root) <= h + 1
    out = {root: h + 1}
    stack = [root]
    while stack:
        v = stack.pop()
        for i, c in enumerate(sorted(children.get(v, []), key=lambda c: -req[c])):
            out[c] = out[v] - 1 - i
            assert out[c] >= req[c]
            stack.append(c)
    return out


@dataclass
class CheckPlan:
    """The complete layout of one check tree (nodes = in-code data indices; the representative rep is a
    physical qubit number)."""
    tree: str
    order: list[int]                         # the nodes' (in-code data indices) binomial-tree order; order[0] = the root
    steps: list[list[tuple[int, int]]]       # forward tree (node pairs (parent, child), in-code data indices)
    internal: list[int]                      # internal nodes (the data itself enters the tree; the partner acts as flag)
    bare: int                                # the partner-less data qubit (a leaf)
    partner: dict[int, int] = field(default_factory=dict)   # in-code data index → partner physical number
    rep: dict[int, int] = field(default_factory=dict)       # in-code data index → the tree's representative physical number
    layering: str = "asap"
    ring_perm: tuple = ()

    @property
    def depth(self) -> int:
        return len(self.steps)

    @property
    def root(self) -> int:
        return self.order[0]


def plan_check(code: BCCode, lay: SyndromeLayout, tree: str, partner_base: int,
               ring_order: tuple[int, ...] = tuple(range(7)), layering: str = "asap",
               ring_perm: tuple[int, ...] | None = None) -> CheckPlan:
    """Lay out the check tree. ring_order = the order in which a ring's 7 positions enter the binomial tree
    (default 0..6); ring_perm = the order in which the rings enter the tree (default per code.rings(); the
    0th ring contains the root). layering: "asap" = the binomial tree's own layer numbers; "alap" = the same tree with every subtree joining as late as possible (see alap_layers),
    bare takes the earliest-joining leaf (its partner is the most expensive anyway)."""
    if tree not in TREES or layering not in LAYERINGS:
        raise ValueError(f"tree must be one of {TREES}, layering must be one of {LAYERINGS}")
    all_rings = list(code.rings())
    perm = tuple(range(len(all_rings))) if ring_perm is None else tuple(ring_perm)
    assert sorted(perm) == list(range(len(all_rings)))
    rings = [[code.ring_qubits(all_rings[i])[j] for j in ring_order] for i in perm]
    if tree == "flat":
        order = [q for rq in rings for q in rq]
        steps = binomial_steps(order)
    else:
        inner = [binomial_steps(rq) for rq in rings]
        steps = [[pr for st in inner for pr in st[t]] for t in range(len(inner[0]))]
        steps += binomial_steps([rq[0] for rq in rings])
        order = [q for rq in rings for q in rq]       # root = the 0th ring's ring root
    parents = {p for st in steps for p, _ in st}
    leaves = [q for q in order if q not in parents]
    internal = [q for q in order if q in parents]
    bare = leaves[-1]
    if layering == "alap":
        lay_of = alap_layers(order[0], steps)
        h = len(steps)
        steps = [[pr for st in steps for pr in st if lay_of[pr[1]] == t] for t in range(1, h + 1)]
        bare = min(reversed(leaves), key=lambda q: lay_of[q])
    plan = CheckPlan(tree, order, steps, internal, bare)
    plan.layering, plan.ring_perm = layering, perm
    k = 0
    for q in order:
        if q == bare:
            plan.rep[q] = lay.data[q]
            continue
        plan.partner[q] = partner_base + k
        k += 1
        plan.rep[q] = lay.data[q] if q in parents else plan.partner[q]
    assert order[0] in parents and len(plan.partner) == code.n - 1
    return plan


@dataclass
class ZFlagPlan:
    """Chan-style (arXiv:2609.17706 §6) Z flags. Each flag f (|0⟩) does CX(rep→f) on a pair of tree nodes
    (u, v) before the tree and the mirror image after the reverse tree, then M f at the end: the flag = the
    change of Z_u Z_v between the two couplings. Pulled into the middle of the sandwich, Z_u (coupled before
    u's parent edge) becomes the product of Z along u's path to the root, so the (u, v) flag = the symmetric
    difference of the two root paths (the root always cancels; fault-free value identically 0).
    Placement ("flags between tree-adjacent qubits"): for every node p with internal children, arrange its
    internal children by joining layer as c1, c2, … and place flags (p, c1), (c1, c2), …: the mid-sandwich
    operators are Z_{c1}, Z_{c1}Z_{c2}, …, which span all Z_{c_i} — the same detection power as "one flag per
    edge", but every node uses ≤ 3 couplings (with per-edge flags, the p side of the parent-edge flag would
    make hub nodes like the root occupy many layers). Leaves get none (a leaf X lands only on itself).
    Schedule: the coupling on node u must precede u's parent edge (determinism) and u's first child edge
    (otherwise during the span where u has already copied to its children but is not yet coupled, an X landing
    on u would be copied by the reverse tree into the subtree without being flagged); the root is only bound by
    "before the root MX". Couplings are squeezed into free qubits of the tree layers where possible; those
    that do not fit go into extra layers before the tree, mirrored in reverse order after the reverse tree."""
    edges: list[tuple[int, int]]                 # the node pairs (u, v) the flags couple (in-code data indices)
    flags: list[int]                             # physical flag numbers (same order as edges)
    in_tree: list[list[tuple[int, int]]]         # (control physical number, flag physical number) riding along in tree layer t
    extra: list[list[tuple[int, int]]]           # extra layers before the tree (in time order; mirrored in reverse order after the reverse tree)


def plan_zflags(plan: CheckPlan, flag_base: int) -> ZFlagPlan:
    h = len(plan.steps)
    rep = plan.rep
    parent_layer: dict[int, int] = {}
    first_child: dict[int, int] = {}
    children: dict[int, list[tuple[int, int]]] = {}
    for t, st in enumerate(plan.steps):
        for a, b in st:
            parent_layer[b] = t
            first_child.setdefault(a, t)
            children.setdefault(a, []).append((t, b))
    edges = []
    for q in plan.order:                         # node order = binomial-tree order, root first
        chain = [q] + [b for _, b in sorted(children.get(q, [])) if b in first_child]
        edges += [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
    flags = [flag_base + i for i in range(len(edges))]

    def deadline(u):
        return h if u == plan.root else min(parent_layer[u], first_child.get(u, h))

    cxs = sorted(((deadline(u), rep[u], f) for (a, b), f in zip(edges, flags) for u in (a, b)),
                 key=lambda x: (x[0], x[2], x[1]))
    busy = [set(q for a, b in st for q in (rep[a], rep[b])) for st in plan.steps]
    in_tree: list[list[tuple[int, int]]] = [[] for _ in range(h)]
    extra: list[list[tuple[int, int]]] = []
    extra_busy: list[set] = []
    for dl, q, f in cxs:
        for t in range(dl):
            if q not in busy[t] and f not in busy[t]:
                busy[t] |= {q, f}
                in_tree[t].append((q, f))
                break
        else:
            for k, eb in enumerate(extra_busy):
                if q not in eb and f not in eb:
                    eb |= {q, f}
                    extra[k].append((q, f))
                    break
            else:
                extra.append([(q, f)])
                extra_busy.append({q, f})
    return ZFlagPlan(edges, flags, in_tree, extra)


def double_check(tl: Timeline, lay: SyndromeLayout, plan: CheckPlan, gates: tuple[str, str],
                 last_slot=None, labels: list | None = None, root_kick_rec: int | None = None,
                 front: bool = True, back: bool = True, tag: str = "check", zflags: ZFlagPlan | None = None) -> dict:
    """Emit the double check (2h + 6 steps). gates = (front gate, back gate): ("T", "T_DAG") for the clifft
    version, ("S", "S_DAG") for the stim surrogate version.
    last_slot(step): parallel operations squeezed into the last step (Bell a/b RX/R). labels: step-segment
    names appended as the circuit grows (for census/positioning).
    root_kick_rec: stim_ref version only — its root MX's fault-free value is m0 (random); after the root RX a
      noiseless CZ rec root-qubit makes the reset root consistent with the measured value (otherwise, when
      m0 = 1, the reset amounts to a Z on the root data); for the clifft/stim versions the fault-free value is
      always 0 and this is unneeded. The collection qubit is the data itself (measured, reset, reused), and
      stim_ref has only the relative frame (ref_frame="rel"): a noiseless CX(root → reference
      qubit) would kick the root's measured-away Z value onto the reference qubit as an X, destroying c_r, so
      these variants do not support the absolute frame (build_route2 refuses).
    front/back = False: do not emit the first step's data T / the last step's data T† (used when seq2b's two
      sandwiches cancel T†·T); the steps stay; tag = the step-name prefix.
    zflags (check="zflag"): flag R merged into the first step, coupling CX merged into tree layers or extra
      pre-tree layers (mirrored after the reverse tree), M merged into the cxA2 step; None emits no flags.
    Returns {"root": root MX measurement record, "partners": [(in-code data index, partner MX record)]}
    (plus "flags": [M records] when there are flags)."""
    data = [lay.data[q] for q in range(lay.code.n)]
    pairs_a = [(plan.partner[q], lay.data[q]) for q in plan.order if q in plan.partner]
    partners = [plan.partner[q] for q in plan.order if q in plan.partner]
    rep = plan.rep
    lab = labels if labels is not None else []

    def run(name, *fills):
        tl.run_step(*fills)
        lab.append(name)

    zf = zflags
    zin = zf.in_tree if zf is not None else [[] for _ in plan.steps]
    out = {}
    if zf is None:
        run(f"{tag}:T", (lambda s: s.gate1(gates[0], data)) if front else None, lambda s: s.reset("X", partners))
    else:
        run(f"{tag}:T", (lambda s: s.gate1(gates[0], data)) if front else None, lambda s: s.reset("X", partners),
            lambda s: s.reset("Z", zf.flags))
    run(f"{tag}:cxA1", lambda s: s.cx(pairs_a))
    for j, ex in enumerate(zf.extra if zf is not None else []):
        run(f"{tag}:zflag_pre{j + 1}", lambda s, ex=ex: s.cx(ex))
    for t, st in enumerate(plan.steps):
        run(f"{tag}:tree{t + 1}", lambda s, st=st, t=t: s.cx([(rep[a], rep[b]) for a, b in st] + zin[t]))
    run(f"{tag}:MXroot", lambda s: out.__setitem__("root", s.measure("X", [rep[plan.root]])[0]))
    run(f"{tag}:RXroot", lambda s: s.reset("X", [rep[plan.root]]))
    if root_kick_rec is not None:
        tl.free(f"CZ rec[{root_kick_rec - tl.num_measurements}] {rep[plan.root]}")
    for t, st in reversed(list(enumerate(plan.steps))):
        run(f"{tag}:untree{t + 1}", lambda s, st=st, t=t: s.cx([(rep[a], rep[b]) for a, b in st] + zin[t]))
    for j, ex in reversed(list(enumerate(zf.extra if zf is not None else []))):
        run(f"{tag}:zflag_post{j + 1}", lambda s, ex=ex: s.cx(ex))
    if zf is None:
        run(f"{tag}:cxA2", lambda s: s.cx(pairs_a))
    else:
        run(f"{tag}:cxA2", lambda s: s.cx(pairs_a), lambda s: out.__setitem__("flags", s.measure("Z", zf.flags)))

    def _last(s):
        if back:
            s.gate1(gates[1], data)
        out["partners"] = list(zip([q for q in plan.order if q in plan.partner], s.measure("X", partners)))

    run(f"{tag}:Tdag", _last, last_slot)
    return out


# --------------------------------------------------------------------------------------------------
# Just-in-time (JIT) schedule: schedule="jit"
# --------------------------------------------------------------------------------------------------

@dataclass
class CheckSchedule:
    """JIT schedule table. ops[0] = the head slot (squeezed into the BC7 measurement step; with
    latency_steps > 0, into the last latency step), ops[1..B] = the check body's B steps, ops[B+1] = the tail
    slot (squeezed into the BC13 round-1 reset step). Each element = {kind: list}."""
    plan: CheckPlan
    F0: int                                  # forward tree layer t lives in body step F0 + t
    B: int                                   # number of body steps = F0 + 2h + 3
    first: dict                              # node → its first layer in the tree (leaf = joining layer; internal node = earliest child layer)
    ops: list
    labels: list


def jit_schedule(plan: CheckPlan, lay: SyndromeLayout, ff_free: set) -> CheckSchedule:
    """Every qubit is only present when needed (README rule 5); each qubit's operation order is the same as
    sync (operations on different qubits commute, the ideal circuit is equivalent):
      · tree layers: forward layer t at F0 + t, root MX at F0 + h + 1, root RX at F0 + h + 2, reverse layer t
        at mirror(F0 + t), mirror(k) = 2F0 + 2h + 3 − k;
      · node v (a = F0 + first[v], z = mirror(a)): with a partner — partner RX and data T at a − 2, cxA1 at
        a − 1, cxA2 at z + 1, data T† and partner MX at z + 2; bare — T at a − 1, T† at z + 1;
      · head slot (step 0 = the BC7 measurement step) holds only the T of data untouched by the X feedforward
        (ff_free, in-code indices; T cannot cross an X frame) and the partner RX; when impossible (some data
        that must take T at step 0 lies in the feedforward support) it falls back to F0 = 2 (the head slot
        holds only RX, equivalent to no merging);
      · tail slot (step B + 1 = the BC13 round-1 reset step, where the BC(ℓ,7) data are idle anyway) holds the T†
        and the partner MX."""
    h = plan.depth
    first: dict[int, int] = {}
    for t, st in enumerate(plan.steps, 1):
        for a, b in st:
            first[a] = min(first.get(a, t), t)
            first[b] = min(first.get(b, t), t)

    def t_step(v, F0):
        return F0 + first[v] - (2 if v in plan.partner else 1)

    F0 = 1 if all(t_step(v, 1) >= (0 if v in ff_free else 1) for v in plan.order) else 2
    B = F0 + 2 * h + 3

    def mirror(k):
        return 2 * F0 + 2 * h + 3 - k

    ops = [{} for _ in range(B + 2)]

    def add(k, kind, items):
        assert 0 <= k <= B + 1, (k, kind)
        ops[k].setdefault(kind, []).extend(items)

    rep = plan.rep
    for t, st in enumerate(plan.steps, 1):
        prs = [(rep[a], rep[b]) for a, b in st]
        add(F0 + t, "CX", prs)
        add(mirror(F0 + t), "CX", prs)
    add(F0 + h + 1, "MXroot", [rep[plan.root]])
    add(F0 + h + 2, "RXroot", [rep[plan.root]])
    for v in plan.order:
        a = F0 + first[v]
        z = mirror(a)
        d = lay.data[v]
        if v not in plan.partner:                 # bare: the data itself is the representative, no partner
            add(a - 1, "T", [d])
            add(z + 1, "Tdag", [d])
            continue
        p = plan.partner[v]
        add(a - 2, "T", [d])
        add(a - 2, "RX", [p])
        add(a - 1, "CX", [(p, d)])
        add(z + 1, "CX", [(p, d)])
        add(z + 2, "Tdag", [d])
        add(z + 2, "MX", [(v, p)])
    labels = []
    for k in range(1, B + 1):
        if k <= F0:
            labels.append(f"check:pre{k}")
        elif k <= F0 + h:
            labels.append(f"check:tree{k - F0}")
        elif k == F0 + h + 1:
            labels.append("check:MXroot")
        elif k == F0 + h + 2:
            labels.append("check:RXroot")
        elif k <= F0 + 2 * h + 2:
            labels.append(f"check:untree{mirror(k) - F0}")
        else:
            labels.append(f"check:post{k - F0 - 2 * h - 2}")
    return CheckSchedule(plan, F0, B, first, ops, labels)


def apply_ops(s, o: dict, gates: tuple[str, str], out: dict) -> None:
    """Register one cell of a schedule table into step s (fixed registration order within a step: RX, T, T†,
    CX, MX, root MX, root RX)."""
    if o.get("RX"):
        s.reset("X", o["RX"])
    if o.get("T"):
        s.gate1(gates[0], o["T"])
    if o.get("Tdag"):
        s.gate1(gates[1], o["Tdag"])
    if o.get("CX"):
        s.cx(o["CX"])
    if o.get("MX"):
        recs = s.measure("X", [p for _, p in o["MX"]])
        out.setdefault("pmx", {}).update(zip([v for v, _ in o["MX"]], recs))
    if o.get("MXroot"):
        out["root"] = s.measure("X", o["MXroot"])[0]
    if o.get("RXroot"):
        s.reset("X", o["RXroot"])
    if o.get("MZ"):
        out.setdefault("fmz", {}).update(zip(o["MZ"], s.measure("Z", o["MZ"])))


def double_check_jit(tl: Timeline, sched: CheckSchedule, gates: tuple[str, str], out: dict, last_slot=None,
                     labels: list | None = None, root_kick_rec: int | None = None, ref_coupler=None) -> None:
    """Emit the B body steps of the JIT schedule (the head and tail slots are squeezed by the caller into the
    BC7 measurement step and the BC13 round-1 reset step: `lambda s: apply_ops(s, sched.ops[0], gates, out)`
    etc.). last_slot is squeezed into the body's last step (Bell a/b resets). After committing the tail slot,
    call finish_partners(sched, out) to assemble out["partners"].
    ref_coupler (the stim_ref version, boundaries.ref_coupler's return value): a noiseless
    CX(collection qubits → all reference qubits) at the step given by sched_ref_coupling(sched), before that
    step's other operations."""
    lab = labels if labels is not None else []
    plan = sched.plan
    kc, qc = sched_ref_coupling(sched) if ref_coupler is not None else (None, [])
    cpl = ref_coupler(qc) if ref_coupler is not None else None
    for k in range(1, sched.B + 1):
        o = sched.ops[k]
        tl.run_step(cpl if k == kc else None, lambda s, o=o: apply_ops(s, o, gates, out),
                    last_slot if k == sched.B else None)
        lab.append(sched.labels[k - 1])
        if o.get("RXroot") and root_kick_rec is not None:
            tl.free(f"CZ rec[{root_kick_rec - tl.num_measurements}] {plan.rep[plan.root]}")


def sched_ref_coupling(sched: CheckSchedule) -> tuple[int, list[int]]:
    """stim_ref absolute-frame coupling point (body step number k, collection qubits): pipe (PipePlan) only —
    r1 and r2 each control all reference qubits (both accumulators' MX measure one ∏Ȳ each, so both must be
    merged into ∏X_R), placed at the **start** of step k (before the step's other operations), with
    k = max of the two accumulators' first-feed steps + 1 (4 for ℓ=2/3/5 alike).
    Rationale for the position: the coupling must fall after each accumulator's first feed and before its last
    feed; otherwise an X_acc in the window after RX but before the first feed (trivial under a true T) would be
    recorded as a global c flip (a weight-1 silent column). It sits at the step start rather than the step end
    because pipe's accumulators feed data every step; with an end-of-step coupling, a "post-gate noise
    X_acc X_tgt ≡ pre-gate X_acc" cannot cross the coupling and the twin sides are not separable by
    instruction position (the L′ rule of checks/twin_gate judges the side by position); at the step start the
    twin sides are exactly the previous step's and this step's post-gate noise. jit's root is the data itself,
    unsupported (see double_check's root_kick_rec note). See core/boundaries.py "route-2 boundaries" and
    checks/twin_gate.py."""
    plan = sched.plan
    if not isinstance(plan, PipePlan):
        raise ValueError("the stim_ref absolute frame supports only the pipe schedule (jit's collection qubits are data, measured then reset and reused)")
    accs = [plan.acc, plan.partner[plan.root]]
    first = {q: min(k for k, o in enumerate(sched.ops) for c, _ in o.get("CX", []) if c == q) for q in accs}
    last = {q: max(k for k, o in enumerate(sched.ops) for c, _ in o.get("CX", []) if c == q) for q in accs}
    k = max(first.values()) + 1
    if any(k > last[q] for q in accs):
        raise ValueError(f"the pipe accumulators' feed window is too short for the coupling (first feeds {first}, last feeds {last})")
    return k, accs


def cat_ref_coupling(plan: "CatPlan") -> tuple[int, list[int]]:
    """CATM3_Z's stim_ref coupling point (absolute step t_c, the three trees' merge roots): t_c = the maximum
    of the three merge roots' cat-joining steps (joining = being the target of a split CX, or the root RX);
    the coupling is placed after that step's other operations. At that point all three roots are already in
    their cats; the coupling merges X_R into the three roots' MX, making all three root detectors
    (rootA ⊕ m0, B ⊕ A, C ⊕ B) deterministic."""
    roots = [plan.roots[X] for X in CAT_TREES]
    return max(plan.trees[X]["join"][plan.roots[X]] for X in CAT_TREES), roots


def finish_partners(sched: CheckSchedule, out: dict) -> dict:
    plan = sched.plan
    out["partners"] = [(q, out["pmx"][q]) for q in plan.order if q in plan.partner]
    return out


def jit_ring_perm(code: BCCode, lay: SyndromeLayout, tree: str, partner_base: int, ring_order, ff_free: set):
    """Ring order for JIT: the ring slots holding nodes that must take T in the head slot (the BC7 measurement
    step) are preferentially filled with rings entirely outside the X feedforward support (the position
    structure is ring-independent, so only positions matter). If they do not fit, return the default order
    (jit_schedule then falls back to F0 = 2)."""
    plan0 = plan_check(code, lay, tree, partner_base, ring_order, layering="alap")
    sch = jit_schedule(plan0, lay, set(range(code.n)))
    early = {v for v in plan0.order if v in plan0.partner and sch.first[v] == 1}
    pos_of = {q: i // 7 for i, q in enumerate(plan0.order)}
    early_pos = sorted({pos_of[v] for v in early})
    rings = list(code.rings())
    free = [i for i, d in enumerate(rings) if all(q in ff_free for q in code.ring_qubits(d))]
    if len(free) < len(early_pos):
        return None
    rest = [i for i in range(len(rings)) if i not in free]
    perm = [None] * len(rings)
    for pos, r in zip(early_pos, free):
        perm[pos] = r
    others = [r for r in free[len(early_pos):]] + rest
    for pos in range(len(rings)):
        if perm[pos] is None:
            perm[pos] = others.pop(0)
    return tuple(perm)


# --------------------------------------------------------------------------------------------------
# Dual-accumulator pipeline: schedule="pipe"
# --------------------------------------------------------------------------------------------------

PIPE_SPLIT = ((6,), (4, 5), (0, 1, 2, 3))   # the split ring: ring-order positions (indices into ring_order) split into 1 + 2 + 4 blocks
PIPE_MAX_W = 4                               # at most how many rings per whole-ring subtree in the middle section


def _pipe_shape(kind: str, k) -> dict:
    """Abstract subtree shape, nodes = (ring slot, ring_order index). kind="W": k whole rings (each ring a
    binomial tree + the ring roots a binomial tree, as in the ring tree); kind="H"/"T": one block of the head
    ring / tail ring (the split ring), k = the position tuple (ring_order indices, binomial tree);
    kind="F": a binomial tree of k arbitrary data. Layer numbers use alap_layers, then shift to "the deepest
    leaf's edge in layer 1, the root's last child edge in layer d". Returns d, nodes, root, edges
    [(parent, child, relative layer)], first (each node's first tree operation's relative layer; when
    d = 0, d + 1 = the root-feeding step), children."""
    if kind == "W":
        rings = [[(r, j) for j in range(7)] for r in range(k)]
        steps = [[pr for rq in rings for pr in binomial_steps(rq)[t]] for t in range(3)]
        steps += binomial_steps([rq[0] for rq in rings])
    elif kind == "F":                                       # flat: a binomial tree of k arbitrary data
        rings = [[(0, j) for j in range(k)]]
        steps = binomial_steps(rings[0])
    else:
        rings = [[(0, j) for j in k]]
        steps = binomial_steps(rings[0])
    nodes = [x for rq in rings for x in rq]
    root = nodes[0]
    if not steps:
        return dict(kind=kind, k=k, d=0, nodes=nodes, root=root, edges=[], first={root: 1}, children={})
    L = alap_layers(root, steps)
    lo = min(L.values())
    L = {v: x - lo + 1 for v, x in L.items()}
    d = L[root] - 1
    children: dict = {}
    for st in steps:
        for a, b in st:
            children.setdefault(a, []).append(b)
    edges = [(a, b, L[b]) for st in steps for a, b in st]
    first = {v: min([L[v]] * (v != root) + [L[c] for c in children.get(v, [])]) for v in nodes}
    return dict(kind=kind, k=k, d=d, nodes=nodes, root=root, edges=edges, first=first, children=children)


def _pipe_place(sh: dict, s: int) -> dict:
    """Place the shape on the conveyor at step s (step s feeds r1, step s + 1 feeds r2): absolute layer =
    relative layer + s − 1 − d; returns each ring slot's earliest first-operation layer, the partner/flag idle
    sum (leaf 2(s − a), internal node's flag 2(s − a) + 2, root of a d = 0 shape 0), and the most expensive
    leaf idle (kept as the bare candidate)."""
    off = s - 1 - sh["d"]
    ring_min: dict = {}
    idle, leaf_max = 0, 0
    for v in sh["nodes"]:
        a = sh["first"][v] + off
        ring_min[v[0]] = min(ring_min.get(v[0], 99), a)
        if sh["d"] == 0:
            continue
        if v in sh["children"]:
            idle += 2 * (s - a) + 2
        else:
            idle += 2 * (s - a)
            leaf_max = max(leaf_max, 2 * (s - a))
    n_at2 = sum(sh["first"][v] + off == 2 for v in sh["nodes"])
    return dict(ring_min=ring_min, idle=idle, leaf_max=leaf_max, end=s + 1 + sh["d"] + 1, n_at2=n_at2)


def pipe_config_flat(n: int, n_free: int):
    """pipe for tree="flat": the n − 1 data other than d0 are cut into binomial-tree blocks F(m), one block
    per step s (empty steps allowed). A DP over ascending B (state = step, remaining nodes, feedforward-free
    data used), taking the minimum partner/flag idle sum (ties broken by lexicographically smallest block
    sequence). Returns (B, the sequence [("F", m, s)]); nodes whose first operation is in layer 2 must be
    feedforward-free data (≤ n_free of them)."""
    shapes: dict = {}
    for B in range(8, 64):
        S = list(range(3, B - 1))
        opts = {}
        for s in S:
            opts[s] = []
            m = 1
            while True:
                if m not in shapes:
                    shapes[m] = _pipe_shape("F", m)
                sh = shapes[m]
                if sh["d"] > s - 2 or s + sh["d"] + 2 > B:
                    break
                pl = _pipe_place(sh, s)
                opts[s].append((m, pl["idle"], pl["n_at2"]))
                m += 1
        from functools import lru_cache

        @lru_cache(maxsize=None)
        def go(i, r, u):
            if r == 0:
                return (0, ())
            if i == len(S):
                return None
            best = go(i + 1, r, u)
            for m, idle, n2 in opts[S[i]]:
                if m > r or u + n2 > n_free:
                    continue
                sub = go(i + 1, r - m, u + n2)
                if sub is not None:
                    cand = (sub[0] + idle, ((m, S[i]),) + sub[1])
                    if best is None or cand < best:
                        best = cand
            return best
        res = go(0, n - 1, 0)
        go.cache_clear()
        if res is not None:
            return B, [("F", 1, 2)] + [("F", m, s) for m, s in res[1]]
    raise ValueError("pipe(flat): no placement satisfies the feedforward constraint")


def pipe_eval(seq) -> tuple:
    """Evaluate a sequence [(kind, k, s)]: (B, partner/flag idle sum − bare leaf, the ring slots that must be
    free: [head ring?] + W ring slots + [tail ring?]); None if illegal.
    d0 = the sequence's first entry ("H", (j,), 2): T at step 1, needs no feedforward-free slot."""
    B, cost, leaf_max, need_w = 0, 0, 0, []
    need_h = need_t = has_t = False
    for kind, k, s in seq[1:]:
        pl = _pipe_place(_pipe_shape(kind, k), s)
        if min(pl["ring_min"].values()) < 2:
            return None
        B, cost, leaf_max = max(B, pl["end"]), cost + pl["idle"], max(leaf_max, pl["leaf_max"])
        lo2 = [pl["ring_min"][r] == 2 for r in sorted(pl["ring_min"])]
        if kind == "W":
            need_w += lo2
        elif kind == "H":
            need_h = need_h or lo2[0]
        else:
            has_t, need_t = True, need_t or lo2[0]
    assert seq[0][0] == "H" and seq[0][2] == 2 and len(seq[0][1]) == 1
    B = max(B, seq[-1][2] + 2)
    return B, cost - leaf_max, [need_h] + need_w + ([need_t] if has_t else [])


def pipe_config(n_rings: int, n_free: int, max_feeds: int | None = None):
    """Exhaust the family "head ring a split into 1+2+4 (d0 = the 1-block, at step 2; the 2- and 4-blocks at
    steps 3, 4) + a middle section of whole rings W(k) (one per step) + an optional tail ring b split into
    4+2+1"; returns (B, the sequence, the ring slots that must be free). Sequence elements = (kind, k, s).
    Constraints: a node's first operation layer ≥ 2; the ring slots whose first operation is in layer 2
    (partner/data T lands in the head slot = the BC7 measurement step) must be feedforward-free rings, at most
    n_free of them; max_feeds: how many times each accumulator may be fed (= sequence length). Objective:
    shortest B, then fewest partner/flag idles (minus the bare), then fewer subtrees, then lexicographic
    order."""
    H = [("H", PIPE_SPLIT[0], 2), ("H", PIPE_SPLIT[1], 3), ("H", PIPE_SPLIT[2], 4)]

    def comps(m):
        if m == 0:
            yield ()
            return
        for k in range(1, min(PIPE_MAX_W, m) + 1):
            for rest in comps(m - k):
                yield (k,) + rest
    best = None
    for tail in (0, 1):
        m = n_rings - 1 - tail
        if m < 0:
            continue
        for mid in comps(m):
            seq = list(H)
            s = 5
            for k in mid:
                seq.append(("W", k, s))
                s += 1
            if tail:
                seq += [("T", PIPE_SPLIT[2], s), ("T", PIPE_SPLIT[1], s + 1), ("T", PIPE_SPLIT[0], s + 2)]
            if max_feeds is not None and len(seq) > max_feeds:
                continue
            ev = pipe_eval(seq)
            if ev is None or sum(ev[2]) > n_free:
                continue
            key = (ev[0], ev[1], len(seq), tuple(seq))
            if best is None or key < best[0]:
                best = (key, seq, ev[2])
    if best is None:
        raise ValueError("pipe: no placement satisfies the feedforward constraint")
    return best[0][0], best[1], best[2]


@dataclass
class PipePlan:
    """The dual-accumulator pipeline layout. order[0] = d0 (its partner = r2); subtrees in root-feeding
    order."""
    tree: str
    order: list[int]
    subtrees: list[dict]                     # each: kind, k, s, d, root, nodes, edges [(parent, child, absolute layer)], first
    partner: dict
    rep: dict
    bare: int
    root: int                                # d0 (detector: its partner's MX ⊕ r1 MX = the second check)
    acc: int                                 # r1's physical number
    B: int
    ring_perm: tuple = ()
    layering: str = "pipe"

    @property
    def depth(self) -> int:
        return max(t["d"] for t in self.subtrees)


def plan_pipe(code: BCCode, lay: SyndromeLayout, partner_base: int, acc_qubit: int, ff_free: set,
              ring_order: tuple[int, ...] = tuple(range(7)), tree: str = "ring", seq=None) -> PipePlan:
    """Instantiate the pipe_config layout: the head block takes the lowest-numbered feedforward-free ring;
    the middle slots that must be free take feedforward-free rings in turn, the others first feedforward rings,
    then the remaining free ones; the tail block takes what is left. tree="flat": per pipe_config_flat's
    blocks, the nodes that must be free take feedforward-free data in turn, the others first feedforward
    data. bare = the leaf with the largest idle (its partner is saved)."""
    if tree not in TREES:
        raise ValueError(f"tree must be one of {TREES}")
    rings = list(code.rings())
    rq = [[code.ring_qubits(d)[j] for j in ring_order] for d in rings]
    if tree == "flat":
        return _plan_pipe_flat(code, lay, partner_base, acc_qubit, ff_free, [q for r in rq for q in r])
    free = [i for i in range(len(rings)) if all(q in ff_free for q in rq[i])]
    non = [i for i in range(len(rings)) if i not in free]
    if seq is None:
        B, seq, need = pipe_config(len(rings), len(free))
    else:                                             # explicit layout (caller-supplied)
        B, _, need = pipe_eval(seq)
        assert sum(need) <= len(free), "the layout needs more feedforward-free rings than available"
    pool_free, pool_non = list(free), list(non)
    slots = []
    for nd in need:
        if nd:
            slots.append(pool_free.pop(0))
        else:
            slots.append(pool_non.pop(0) if pool_non else pool_free.pop(0))
    has_t = any(x[0] == "T" for x in seq)
    head, tail_ring = slots[0], (slots[-1] if has_t else None)
    mids = iter(slots[1:len(slots) - has_t])
    subtrees, order = [], []
    for kind, k, s in seq:
        sh = _pipe_shape(kind, k)
        if kind in ("H", "T"):
            ring_ids = [head if kind == "H" else tail_ring]
        else:
            ring_ids = [next(mids) for _ in range(k)]
        q = {v: rq[ring_ids[v[0]]][v[1]] for v in sh["nodes"]}
        off = s - 1 - sh["d"]
        t = dict(kind=kind, k=k, s=s, d=sh["d"], root=q[sh["root"]], nodes=[q[v] for v in sh["nodes"]],
                 edges=[(q[a], q[b], L + off) for a, b, L in sh["edges"]],
                 first={q[v]: f + off for v, f in sh["first"].items()},
                 internal={q[v] for v in sh["children"]}, rings=ring_ids)
        subtrees.append(t)
        order += t["nodes"]
    return _pipe_finish(code, lay, partner_base, acc_qubit, subtrees, order, B, tuple(dict.fromkeys(slots)), "ring")


def _plan_pipe_flat(code, lay, partner_base, acc_qubit, ff_free, data_order) -> PipePlan:
    free = [q for q in data_order if q in ff_free]
    B, seq = pipe_config_flat(code.n, len(free))
    non = [q for q in data_order if q not in ff_free]
    pool_free, pool_non = list(free), list(non)
    subtrees, order = [], []
    for kind, m, s in seq:
        sh = _pipe_shape(kind, m)
        off = s - 1 - sh["d"]
        q = {}
        for v in sh["nodes"]:
            a = (sh["first"][v] + off) if sh["d"] > 0 else s
            if s > 2 and a == 2:                    # d0 (s = 2) takes T at step 1 and uses no feedforward-free data
                q[v] = pool_free.pop(0)
            else:
                q[v] = pool_non.pop(0) if pool_non else pool_free.pop(0)
        t = dict(kind=kind, k=m, s=s, d=sh["d"], root=q[sh["root"]], nodes=[q[v] for v in sh["nodes"]],
                 edges=[(q[a], q[b], L + off) for a, b, L in sh["edges"]],
                 first={q[v]: f + off for v, f in sh["first"].items()},
                 internal={q[v] for v in sh["children"]}, rings=[])
        subtrees.append(t)
        order += t["nodes"]
    return _pipe_finish(code, lay, partner_base, acc_qubit, subtrees, order, B, (), "flat")


def _pipe_finish(code, lay, partner_base, acc_qubit, subtrees, order, B, ring_perm, tree) -> PipePlan:
    d0 = subtrees[0]["root"]
    assert subtrees[0]["d"] == 0 and len(order) == code.n and sorted(order) == list(range(code.n))
    best, bare = -1, None                       # bare: the leaf with the largest idle (d0 and d = 0 roots excluded)
    for t in subtrees[1:]:
        for v in t["nodes"]:
            if t["d"] > 0 and v not in t["internal"]:
                idle = 2 * (t["s"] - t["first"][v])
                if idle > best:
                    best, bare = idle, v
    plan = PipePlan(tree, order, subtrees, {}, {}, bare, d0, acc_qubit, B, ring_perm=ring_perm)
    k = 0
    for t in subtrees:
        for v in t["nodes"]:
            if v in (bare, d0):
                plan.rep[v] = lay.data[v]
                continue
            plan.partner[v] = partner_base + k
            k += 1
            plan.rep[v] = lay.data[v] if v in t["internal"] else plan.partner[v]
    plan.partner[d0] = partner_base + k               # r2: takes the last position of the partner number segment (the detector is emitted as "d0's partner")
    assert len(plan.partner) == code.n - 1
    return plan


def pipe_schedule(plan: PipePlan, lay: SyndromeLayout, ff_free: set) -> CheckSchedule:
    """pipe's schedule table (same format as jit_schedule: ops[0] head slot, ops[1..B] body, ops[B+1] tail
    slot). Subtree (s): forward edges at their absolute layer L, reverse at 2s + 1 − L; step s does
    CX(r1 → subtree-root representative), step s + 1 CX(r2 → subtree-root representative); node v
    (a = first-operation layer, z = 2s + 1 − a) follows the jit rules for its partner RX/cxA1/cxA2/MX and the
    data T; the data T† always goes to the tail slot (the BC13 round-1 reset step) — DEPOLARIZE1 is invariant
    under conjugation by any one-qubit unitary, so doing T† early or late gives the same noise distribution
    (under a true T as well); putting it in the tail slot keeps clifft's peak width the same as jit.
    d0: T at step 1, CX(r1 → d0) at step 2, CX(r2 → d0) at step 3; r1 is RX'd at step 1 and r2 at step 2; each
    takes its MX after its last feed (r1 is recorded as the root MX, r2 as d0's partner MX)."""
    B = plan.B
    ops = [{} for _ in range(B + 2)]

    def add(k, kind, items):
        assert 0 <= k <= B + 1, (k, kind)
        ops[k].setdefault(kind, []).extend(items)

    rep, r1, d0 = plan.rep, plan.acc, plan.root
    r2 = plan.partner[d0]
    dd = lay.data[d0]
    add(1, "T", [dd])
    add(1, "RX", [r1])
    add(2, "RX", [r2])
    add(2, "CX", [(r1, dd)])
    add(3, "CX", [(r2, dd)])
    add(B + 1, "Tdag", [dd])
    first: dict = {d0: 2}
    for t in plan.subtrees[1:]:
        s = t["s"]
        for a, b, L in t["edges"]:
            add(L, "CX", [(rep[a], rep[b])])
            add(2 * s + 1 - L, "CX", [(rep[a], rep[b])])
        add(s, "CX", [(r1, rep[t["root"]])])
        add(s + 1, "CX", [(r2, rep[t["root"]])])
        for v in t["nodes"]:
            a = t["first"][v] if t["d"] > 0 else s
            z = 2 * s + 1 - a
            first[v] = a
            d = lay.data[v]
            if v == plan.bare:
                add(a - 1, "T", [d])
                add(B + 1, "Tdag", [d])
                continue
            p = plan.partner[v]
            assert a - 2 >= (0 if v in ff_free else 1), (v, a)
            add(a - 2, "T", [d])
            add(a - 2, "RX", [p])
            add(a - 1, "CX", [(p, d)])
            add(z + 1, "CX", [(p, d)])
            add(z + 2, "MX", [(v, p)])
            add(B + 1, "Tdag", [d])
    last = plan.subtrees[-1]["s"]
    add(last + 1, "MXroot", [r1])
    add(last + 2, "MX", [(d0, r2)])
    assert last + 2 <= B
    return CheckSchedule(plan, 0, B, first, ops, [f"check:pipe{k}" for k in range(1, B + 1)])


# Data pairs that must not be adjacent on the ℓ=5 pipe ("flag-Z backlash"): the data error Z_u Z_v (injected
# after the check's last step) plus ≤ 2 ordinary single faults can assemble "all detectors zero, logical
# flipped" (stim S surrogate, pipe single, rounds13 = 1 and 2 give the same result; all 70 data qubits scanned
# pairwise, 90 pairs, all of the weight-3 type). A Z fault on a flag mid-segment propagates to the post
# coupling as Z_u Z_v (one fault); if (u, v) is in this table, that yields a weight-3 malignancy.
# ℓ=3 has almost all data pairs bad (744/861); no table there.
PIPE_ZFLAG_AVOID = {5: frozenset([
    (0, 9), (0, 40), (1, 10), (1, 13), (1, 41), (1, 67), (2, 28), (2, 56), (2, 59), (2, 68), (3, 6), (3, 29),
    (3, 60), (4, 5), (6, 29), (6, 60), (7, 16), (7, 47), (8, 17), (8, 20), (8, 39), (8, 48), (9, 40), (9, 63),
    (9, 66), (10, 13), (10, 67), (11, 12), (13, 67), (14, 23), (14, 54), (15, 24), (15, 27), (15, 46), (15, 55),
    (16, 35), (16, 38), (16, 47), (17, 20), (17, 39), (18, 19), (20, 39), (21, 30), (21, 61), (22, 31), (22, 34),
    (22, 53), (22, 62), (23, 42), (23, 45), (23, 54), (24, 27), (24, 46), (25, 26), (27, 46), (28, 68), (29, 60),
    (29, 69), (30, 49), (30, 52), (30, 61), (31, 34), (31, 53), (32, 33), (34, 53), (35, 38), (35, 47), (36, 37),
    (38, 47), (39, 48), (40, 63), (40, 66), (41, 67), (42, 45), (42, 54), (43, 44), (45, 54), (46, 55), (49, 52),
    (49, 61), (50, 51), (52, 61), (53, 62), (56, 59), (56, 68), (57, 58), (59, 68), (60, 69), (63, 66), (64, 65)])}


def emit_zflag_detectors(tl: Timeline, out: dict, layer: int, index0: int) -> None:
    """check="zflag": each flag M forms its own detector (fault-free value 0), basis recorded as "Z", same
    layer as the root / partners (hard postselection)."""
    for i, r in enumerate(out["flags"]):
        tl.detector([r], layer, "Z", index0 + i)


def ff_x_support(gf: "GaugeFix") -> set:
    """The data (in-code indices) that the X feedforward (and the Z feedforward, same E_c set) may touch."""
    return {q for c in gf.pivots for q in gf.rec_fix[c]}


def emit_check_detectors(tl: Timeline, plan, out: dict, layer: int, m0: int | None = None, index0: int = 0) -> None:
    """Layer-2 detectors: index 0 = the root MX (⊕ m0), index 1.. = each partner's MX (the root's partner
    ⊕ root MX ⊕ m0 = the second check). basis = X. In the stim_ref version the root's partner reading
    contains the post-reset root's X (kicked by m0), so the second check also XORs m0.
    pipe: the root MX = r1, the root's partner = r2 (d0's partner); both have fault-free value m0, the second
    check = r2 ⊕ r1 without an extra m0."""
    ref = [m0] if m0 is not None else []
    kicked = ref if isinstance(plan, CheckPlan) else []
    tl.detector([out["root"]] + ref, layer, "X", index0)
    for i, (q, r) in enumerate(out["partners"]):
        tl.detector([r, out["root"]] + kicked if q == plan.root else [r], layer, "X", index0 + i + 1)


# --------------------------------------------------------------------------------------------------
# Two sequential sandwich checks: check="seq2" (plan a, root only) / "seq2b" (plan b, root + partner)
# --------------------------------------------------------------------------------------------------

@dataclass
class SeqPlan:
    """One seq2 sandwich: a data CX tree (all nodes data) + a fresh root ancilla. steps are (parent, child)
    in-code data indices; root = the tree-root data (in-code index)."""
    tree: str
    order: list[int]
    steps: list[list[tuple[int, int]]]
    root: int
    anc: int                                 # the fresh root (physical number)
    ring_perm: tuple = ()

    @property
    def depth(self) -> int:
        return len(self.steps)


def plan_seq(code: BCCode, lay: SyndromeLayout, tree: str, anc: int,
             ring_order: tuple[int, ...] = tuple(range(7))) -> SeqPlan:
    """seq2's sandwich tree: the same ring/flat binomial tree as plan_check (asap), only every node is
    occupied by the data itself (no partners, no bare)."""
    base = plan_check(code, lay, tree, partner_base=0, ring_order=ring_order)
    return SeqPlan(tree, list(base.order), [list(st) for st in base.steps], base.root, anc, base.ring_perm)


def seq_sandwich(tl: Timeline, lay: SyndromeLayout, plan: SeqPlan, gates: tuple[str, str], tag: str,
                 front: bool = True, back: bool = True, last_slot=None, labels: list | None = None) -> int:
    """Emit one seq2 sandwich (sync): [T] → forward tree h steps (last layer ∥ root RX) → CX(root → tree-root
    data) → reverse tree h steps (first layer ∥ root MX) → [T†]. front/back = False omits that T/T† step (the
    two sandwiches cancel T†·T); last_slot is squeezed into this sandwich's last step. Returns the root MX
    record."""
    data = [lay.data[q] for q in range(lay.code.n)]
    lab = labels if labels is not None else []
    h = plan.depth
    assert h >= 1
    root_d = lay.data[plan.root]
    steps_out: list = []

    def run(name, *fills):
        steps_out.append((name, fills))

    if front:
        run(f"{tag}:T", lambda s: s.gate1(gates[0], data))
    for t, st in enumerate(plan.steps):
        run(f"{tag}:tree{t + 1}", lambda s, st=st: s.cx([(lay.data[a], lay.data[b]) for a, b in st]),
            (lambda s: s.reset("X", [plan.anc])) if t == h - 1 else None)
    run(f"{tag}:cxR", lambda s: s.cx([(plan.anc, root_d)]))
    rec: dict = {}
    for t, st in reversed(list(enumerate(plan.steps))):
        run(f"{tag}:untree{t + 1}", lambda s, st=st: s.cx([(lay.data[a], lay.data[b]) for a, b in st]),
            (lambda s: rec.__setitem__("root", s.measure("X", [plan.anc])[0])) if t == h - 1 else None)
    if back:
        run(f"{tag}:Tdag", lambda s: s.gate1(gates[1], data))
    for i, (name, fills) in enumerate(steps_out):
        extra = (last_slot,) if i == len(steps_out) - 1 else ()
        tl.run_step(*fills, *extra)
        lab.append(name)
    return rec["root"]


def seq_check(tl: Timeline, lay: SyndromeLayout, plans: list, gates: tuple[str, str], merge: str = "none",
              last_slot=None, labels: list | None = None, root_kick_rec: int | None = None) -> dict:
    """Two sequential sandwich checks (sync). plans: two SeqPlans (seq2) or two CheckPlans (seq2b, each with
    its own set of partners). merge="merge": sandwich 1 emits no T†, sandwich 2 no T. Returns {"roots": [...]}
    (seq2) or {"checks": [out1, out2]} (seq2b)."""
    if merge not in MERGES:
        raise ValueError(f"merge must be one of {MERGES}")
    m = merge == "merge"
    if isinstance(plans[0], SeqPlan):
        r1 = seq_sandwich(tl, lay, plans[0], gates, "check1", back=not m, labels=labels)
        r2 = seq_sandwich(tl, lay, plans[1], gates, "check2", front=not m, last_slot=last_slot, labels=labels)
        return {"roots": [r1, r2]}
    o1 = double_check(tl, lay, plans[0], gates, labels=labels, root_kick_rec=root_kick_rec, back=not m, tag="check1")
    o2 = double_check(tl, lay, plans[1], gates, last_slot=last_slot, labels=labels, root_kick_rec=root_kick_rec,
                      front=not m, tag="check2")
    return {"checks": [o1, o2]}


def emit_seq_detectors(tl: Timeline, plans: list, out: dict, layer: int, m0: int | None = None) -> None:
    """seq2: one detector per sandwich = its root MX (⊕ m0, like the current root detector); seq2b: each
    sandwich as in emit_check_detectors (indices continue)."""
    if "roots" in out:
        ref = [m0] if m0 is not None else []
        for i, r in enumerate(out["roots"]):
            tl.detector([r] + ref, layer, "X", i)
        return
    k = 0
    for plan, o in zip(plans, out["checks"]):
        emit_check_detectors(tl, plan, o, layer, m0, index0=k)
        k += 1 + len(o["partners"])


def step_table(plan: CheckPlan, n_data: int) -> list[dict]:
    """The check step table (what each step does, how many data qubits are busy)."""
    rows = [dict(step="c1", ops="data T (front gate) || partner RX", data_busy=n_data)]
    rows.append(dict(step="c2", ops="CX(partner->data)", data_busy=len(plan.partner)))
    for t, st in enumerate(plan.steps):
        nd = len({x for pr in st for x in pr if x in plan.internal or x == plan.bare})
        rows.append(dict(step=f"f{t + 1}", ops=f"forward tree {len(st)} CXs", data_busy=nd))
    rows.append(dict(step="m", ops="root MX", data_busy=1))
    rows.append(dict(step="r", ops="root RX", data_busy=1))
    for t, st in reversed(list(enumerate(plan.steps))):
        nd = len({x for pr in st for x in pr if x in plan.internal or x == plan.bare})
        rows.append(dict(step=f"b{t + 1}", ops=f"reverse tree {len(st)} CXs", data_busy=nd))
    rows.append(dict(step="c3", ops="CX(partner->data)", data_busy=len(plan.partner)))
    rows.append(dict(step="c4", ops="data T-dagger (back gate) || partner MX || Bell a RX / b R", data_busy=n_data))
    for r in rows:
        r["data_idle"] = n_data - r["data_busy"]
    return rows


# ==================================================================================================
# 8. The three-cat-tree double check (check="catm3z", the current route-2 default)
# ==================================================================================================
# Implements one parameter set: three trees, spread0, merge_rule="cut", prep_window=-8, the merge moved into
# the BC13 first round, bad-pair avoidance. The generated circuits are pinned by md5 in
# tests/test_route2_catm3z.py.

CAT_TREES = "ABC"
# The three trees' zero-idle staggered feeding (spread0): three roles P: f@1, g@2; Q: g@3, f@4; R: f@3, g@4
# (each entry = (data 0=f/1=g, step)); pair i takes role (x + i) mod 3 on tree x. f's window [1,4], g's
# [2,4]; each worker's two feeds are adjacent, adding no cat-qubit idle.
CAT_SPREAD0 = (((0, 1), (1, 2)), ((1, 3), (0, 4)), ((0, 3), (1, 4)))
CAT_PREP_WINDOW = -8                     # the earliest BC7 step usable for a cat split (−8 = the BC7 CX layer-1 step)
CAT_KINDS = ("RX", "R", "T", "Tdag", "CX", "MX", "MZ")


def cat_match_pairs(F: list[int], G: list[int], avoid: frozenset) -> list[tuple[int, int]]:
    """Match F and G one-to-one, avoiding avoid (in-code (small, large) pairs). Position alignment +
    augmenting-path matching."""
    bad = lambda f, g: (min(f, g), max(f, g)) in avoid  # noqa: E731
    match = {}                                         # g -> f

    def aug(f, seen):
        for g in G:
            if g in seen or bad(f, g):
                continue
            seen.add(g)
            if g not in match or aug(match[g], seen):
                match[g] = f
                return True
        return False
    for f, g in zip(F, G):
        if not bad(f, g):
            match[g] = f
    unmatched = [f for f in F if f not in match.values()]
    for f in unmatched:
        if not aug(f, set()):
            raise ValueError("cat check: F, G cannot be matched (too many bad pairs)")
    inv = {f: g for g, f in match.items()}
    return [(f, inv[f]) for f in F]


def cat_feeds(code: BCCode, ff_free: set, avoid: frozenset):
    """The three trees' conveyor-2 data feeding (spread0). f ∈ F = data untouched by the X feedforward (T in
    the head slot), g ∈ G = the rest (T at step 1). Returns ({tree: [(worker number k, in-code data index,
    step)]}, [(f, g)]); worker numbers k = 3·pair number + tree number."""
    F = [q for q in range(code.n) if q in ff_free]
    G = [q for q in range(code.n) if q not in ff_free]
    pairs = cat_match_pairs(F, G, avoid)
    feeds = {X: [] for X in CAT_TREES}
    k = 0
    for i, fg in enumerate(pairs):
        for x, X in enumerate(CAT_TREES):
            feeds[X] += [(k, fg[d], t) for d, t in CAT_SPREAD0[(x + i) % 3]]
            k += 1
    for X in feeds:                                   # sort each worker's two feeds by step
        feeds[X].sort(key=lambda e: (e[0], e[2]))
    return feeds, pairs


def _cat_prep(workers: list, first: dict, busy: dict, t_min: int):
    """The reverse-greedy on-demand cat preparation. first[w] = the first feeding step;
    busy[w] = the set of steps in which w feeds data. Member w must have joined the cat by the end of step
    first[w]−1. Going backwards from the latest step: at step t, the members that can join are
    R_t = currently in the cat and with first[w]−1 ≥ t; the splitters take the members N_t not feeding at
    step t; j = min(|R_t|, ⌊|N_t|/2⌋).
    Returns (split {t: [(splitter, new member)]}, join {w: joining step}, root, the root RX's step)."""
    present = set(workers)
    join, split = {}, {}
    t = max(first[w] - 1 for w in workers)
    while len(present) > 1:
        if t <= t_min:
            raise ValueError(f"the cat does not fit in t ≥ {t_min} ({len(present)} left)")
        N = sorted(w for w in present if t not in busy[w])
        R = sorted((w for w in present if first[w] - 1 >= t), key=lambda w: (-first[w], w))
        j = min(len(R), len(N) // 2)
        out_ = R[:j]                                   # joining the cat at step t: those in R with the latest first feed
        splitters = [w for w in sorted(N, key=lambda w: (first[w], w)) if w not in out_][:j]
        assert len(splitters) == j
        for u, v in zip(splitters, out_):
            split.setdefault(t, []).append((u, v))
            join[v] = t
            present.discard(v)
        t -= 1
    root = next(iter(present))
    join[root] = t                                     # the root is RX'd at step t (and can split from step t+1 on)
    return split, join, root, t


def _cat_hook_sets(split: dict, join: dict, feeds_of: dict):
    """Preparation hooks: a member u taking an X at step t (no earlier than its
    joining step) propagates through its later splits to the whole subtree S. Returns [(S, data damage D(S))],
    deduplicated; S = the whole cat (X^{⊗cat} is a stabilizer) does not count."""
    by_u: dict[int, list] = {}
    for t, prs in split.items():
        for u, v in prs:
            by_u.setdefault(u, []).append((t, v))

    def closure(u, t):
        S = {u}
        for tt, v in by_u.get(u, []):
            if tt > t:
                S |= closure(v, tt)
        return S
    seen, outs = set(), []
    for u, ju in join.items():
        ts = sorted({ju} | {tt for tt, _ in by_u.get(u, [])})
        for t in ts:
            S = frozenset(closure(u, t))
            if S in seen or len(S) == len(join):
                continue
            seen.add(S)
            dmg = frozenset(q for w in S for (q, tq) in feeds_of[w] if tq > t)
            outs.append((S, dmg))
    return outs


def _cat_merge(avail: dict, hooks: list):
    """The merge back-calculation tree (merge rule "cut": every preparation hook set with |S| >= 2 is cut). avail[w] = w's last feeding
    step; step k can merge ⇔ avail[w] < k. At each step, pair up free holders greedily taking the pair that
    "cuts the largest total hook-set weight" (a hook set currently cut 0 → 1e6, 1 → 1e3, 2 → 1, ≥3 → 0);
    a merge = CX(parent → child), the child MZ at the next step. Returns (cx {k: [(parent, child)]},
    mz {child: step}, root, the root's last-used step)."""
    ready = dict(avail)
    alive = set(ready)
    cut = {i: 0 for i in range(len(hooks))}
    mem = [S for S, _ in hooks]
    cx, mz = {}, {}
    k = min(avail.values()) + 1
    while len(alive) > 1:
        avail_k = sorted(q for q in alive if ready[q] < k)
        pairs = []
        pool = set(avail_k)
        while len(pool) >= 2:
            best, bs = None, -1
            pl = sorted(pool)
            for i in range(len(pl)):
                for j in range(i + 1, len(pl)):
                    x, y = pl[i], pl[j]
                    sc = 0
                    for h, S in enumerate(mem):
                        if (x in S) != (y in S):
                            c_ = cut[h]
                            sc += 1e6 if c_ == 0 else 1e3 if c_ == 1 else 1 if c_ == 2 else 0
                    key = (sc, -abs(ready[x] - ready[y]), -x, -y)
                    if best is None or key > bs:
                        best, bs = (x, y), key
            x, y = best
            pool -= {x, y}
            pairs.append((x, y))
            for h, S in enumerate(mem):
                if (x in S) != (y in S):
                    cut[h] += 1
        for x, y in pairs:
            par, ch = (x, y) if (ready[x], x) <= (ready[y], y) else (y, x)
            cx.setdefault(k, []).append((par, ch))
            ready[par] = k
            alive.discard(ch)
            mz[ch] = k + 1
        k += 1
        if k >= 60:
            raise ValueError("the merge tree cannot be completed")
    root = next(iter(alive))
    return cx, mz, root, ready[root]


@dataclass
class CatPlan:
    """The cat-three-tree check's schedule table. ops = {absolute step t: {kind: list}}, kind ∈ CAT_KINDS;
    "CX" items = (control, target), "MX"/"MZ" items = (record key, qubit), the rest = qubits. Absolute step
    numbers:
      the BC7 round: reset t = −9, CX layer k t = k − 9 (−8..−1), measurement step = head slot t = 0; the
      check body t = 1..B; the BC13 first round: reset = tail slot t = B+1, CX layer k t = B+1+k, measurement
      t = B+10.
    Cells with t < 0 or t > B+1 may touch only cat qubits (asserted at construction); t = 0 holds the data T
    (the data untouched by the X feedforward), t = B+1 the whole data T†."""
    ops: dict
    B: int
    cat: list[int]                      # the cat qubits' physical numbers (ascending)
    roots: dict                         # tree → merge root (physical number); the root MX record key is "root<tree>"
    mz_keys: list[str]                  # record keys of the layer-2 Z detectors (trees A, B, C in turn, each ascending by child qubit number)
    roles: dict                         # physical number → "acc<tree>" / "acc<tree>_root"
    feeds: dict                         # tree → [(worker physical number, in-code data index, step)]
    pairs: list                         # (f, g) in-code data indices
    trees: dict                         # tree → preparation / merge details (split, join, t_root, mcx, mz, mx, hook_cuts, …)
    first_t: int
    last_t: int

    def slot(self, t: int, gates: tuple[str, str], out: dict):
        """The parallel slot of step t (None when there is nothing to do)."""
        o = self.ops.get(t)
        if not o:
            return None
        return lambda s: apply_cat_ops(s, o, gates, out)


def plan_cat(code: BCCode, lay: SyndromeLayout, ff_free: set, cat_base: int, avoid: frozenset) -> CatPlan:
    """The CATM3_Z schedule (three trees, feed mode "spread0"). cat_base = the
    first cat qubit's physical number."""
    TR = CAT_TREES
    bfeeds, bpairs = cat_feeds(code, ff_free, avoid)
    tT = {q: (0 if q in ff_free else 1) for q in range(code.n)}
    old = sorted({a for X in TR for a, _, _ in bfeeds[X]})
    phys = {a: cat_base + i for i, a in enumerate(old)}
    feeds = {X: [(phys[a], q, t) for a, q, t in bfeeds[X]] for X in TR}
    B = max(t for X in TR for _, _, t in feeds[X])
    ops: dict[int, dict] = {}
    busy: dict[int, set] = {}

    def add(t, kind, item):
        qs = list(item) if kind == "CX" else [item[1]] if kind in ("MX", "MZ") else [item]
        for q in qs:
            if t in busy.setdefault(q, set()):
                raise AssertionError(f"qubit {q} scheduled twice in step {t} ({kind} {item})")
            busy[q].add(t)
        ops.setdefault(t, {}).setdefault(kind, []).append(item)

    for q in range(code.n):
        add(tT[q], "T", lay.data[q])
    trees, roles, cat = {}, {}, set()
    for X in TR:
        ws = sorted({a for a, _, _ in feeds[X]})
        cat |= set(ws)
        first = {w: min(t for a, _, t in feeds[X] if a == w) for w in ws}
        last = {w: max(t for a, _, t in feeds[X] if a == w) for w in ws}
        fb = {w: {t for a, _, t in feeds[X] if a == w} for w in ws}
        feeds_of = {w: [(q, t) for a, q, t in feeds[X] if a == w] for w in ws}
        split, join, root, t_root = _cat_prep(ws, first, fb, CAT_PREP_WINDOW - 1)
        hooks = _cat_hook_sets(split, join, feeds_of)
        trees[X] = dict(split=split, join=join, root=root, t_root=t_root, first=first, last=last, hooks=hooks)
    for X in TR:
        tr = trees[X]
        add(tr["t_root"], "RX", tr["root"])
        for t, prs in tr["split"].items():
            for u, v in prs:
                add(t - 1, "R", v)
                add(t, "CX", (u, v))
        for a, q, t in feeds[X]:
            add(t, "CX", (a, lay.data[q]))
    mz_keys = []
    for X in TR:
        tr = trees[X]
        cx, mz, root, rlast = _cat_merge(dict(tr["last"]), tr["hooks"])
        tr.update(mcx=cx, mz=mz, mroot=root, mx=rlast + 1)
        for k, prs in cx.items():
            for pr in prs:
                add(k, "CX", pr)
        for ch, k in mz.items():
            add(k, "MZ", (f"mz_{ch}", ch))
        add(tr["mx"], "MX", (f"root{X}", root))
        for w in tr["first"]:
            roles[w] = f"acc{X}"
        roles[root] = f"acc{X}_root"
        medges = [(p_, c) for prs in cx.values() for p_, c in prs]
        tr["hook_cuts"] = [(len(S), len(dmg), sum((a in S) != (b in S) for a, b in medges)) for S, dmg in tr["hooks"]]
        mz_keys += [f"mz_{ch}" for ch in sorted(mz)]
    for q in range(code.n):
        add(B + 1, "Tdag", lay.data[q])
    last_t = max(ops)
    if last_t > B + 10:
        raise ValueError(f"the merge tree does not fit into the BC13 first round (last step {last_t}, limit {B + 10})")
    if min(ops) < -9:
        raise ValueError(f"cat preparation overflows the BC7 round (first step {min(ops)})")
    for t, o in ops.items():                           # within the BC7 round / BC13 first round, only cat qubits may be touched
        if t < 0 or t > B + 1:
            seen = {q for kind, items in o.items() for x in items
                    for q in (x if kind == "CX" else [x[1]] if kind in ("MX", "MZ") else [x])}
            if not seen <= cat:
                raise AssertionError(f"step {t} touched non-cat qubits {sorted(seen - cat)}")
    return CatPlan(ops=ops, B=B, cat=sorted(cat), roots={X: trees[X]["mroot"] for X in TR}, mz_keys=mz_keys,
                   roles=roles, feeds=feeds, pairs=bpairs, trees=trees, first_t=min(ops), last_t=last_t)


def apply_cat_ops(s, o: dict, gates: tuple[str, str], out: dict) -> None:
    """Register one cell of the cat schedule table into step s (fixed registration order: RX, R, T, T†, CX,
    MX, MZ). The MX/MZ measurement records are written into out by
    record key."""
    if o.get("RX"):
        s.reset("X", o["RX"])
    if o.get("R"):
        s.reset("Z", o["R"])
    if o.get("T"):
        s.gate1(gates[0], o["T"])
    if o.get("Tdag"):
        s.gate1(gates[1], o["Tdag"])
    if o.get("CX"):
        s.cx(o["CX"])
    for kind, basis in (("MX", "X"), ("MZ", "Z")):
        if o.get(kind):
            recs = s.measure(basis, [q for _, q in o[kind]])
            out.update(zip([k for k, _ in o[kind]], recs))


def emit_cat_detectors(tl: Timeline, plan: CatPlan, out: dict, layer: int, m0: int | None = None) -> None:
    """Layer-2 detectors: basis-X root combinations A = rootA (the stim_ref version additionally XORs m0),
    B⊕A = rootB ⊕ rootA, C⊕B = rootC ⊕ rootB (adjacent pairwise differences;
    a C⊕A combination would be equivalent for the postselection), index 0..2; afterwards the basis-Z 102
    merged MZ (= cat stabilizers Z_cZ_p, fault-free value 0), index 3.., in the order of plan.mz_keys."""
    ref = [m0] if m0 is not None else []
    TR = CAT_TREES
    tl.detector([out[f"root{TR[0]}"]] + ref, layer, "X", 0)
    for i in range(1, len(TR)):
        tl.detector([out[f"root{TR[i]}"], out[f"root{TR[i - 1]}"]], layer, "X", i)
    for j, k in enumerate(plan.mz_keys):
        tl.detector([out[k]], layer, "Z", len(TR) + j)


def cat_summary(plan: CatPlan) -> dict:
    """A schedule summary of a CatPlan."""
    out = dict(B=plan.B, n_cat=len(plan.cat), first_t=plan.first_t, last_t=plan.last_t, trees={})
    for X in CAT_TREES:
        tr = plan.trees[X]
        cuts = tr["hook_cuts"]
        out["trees"][X] = dict(t_root=tr["t_root"], n_split=sum(len(v) for v in tr["split"].values()),
                               split_steps=sorted(tr["split"]), mx=tr["mx"], n_hooks=len(cuts),
                               min_cut_all=min(c for _, _, c in cuts),
                               min_cut_size_ge2=min([c for s_, _, c in cuts if s_ >= 2] or [99]),
                               merge_steps=sorted(tr["mcx"]), root=tr["mroot"])
    return out
