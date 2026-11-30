"""Boundaries: input blocks (ideal encoding, E(p_init) Z̄, reference-qubit Bell pairs / TPP injection), the
noiseless final-round MPP, and observable readout.

Everything here is a noiseless segment (Timeline.free): no noise, no idle accounting, no step. The two
adapters share the same physical step sequence:
  "stim"   each block ideally |0̄>, plus a noiseless reference qubit R_d (H then CX R_d → the block's 7 qubits)
           forming a logical Bell pair; T acting on R_d is a spectator ((T⊗I)|Φ> = (I⊗T)|Φ>), so the circuit
           contains no T. Observables: obs k = X̄_d X_{R_d}, obs 2ℓ+k = Z̄_d Z_{R_d} (d = rings()[k]).
  "clifft" each block ideally |+̄>, TPP Z̄_d yields T̄|+̄>; at the end, after TPP_DAG Z̄_d, a noiseless MPP
           X̄_d, obs k = T-basis readout of ring d.
The DEP1 wait step after the input blocks is not here: it coincides with the round-1 ancilla reset (the reset
step of rounds.syndrome_round; the scheduler adds the data idle DEP1 automatically), so the input data idle
exactly once before the first CX layer.
"""
from __future__ import annotations

import numpy as np

from .codes import gf2
from .rounds import SyndromeLayout
from .timeline import Timeline

VERSIONS = ("stim", "clifft")


def _prod(pauli: str, qs) -> str:
    return "*".join(f"{pauli}{q}" for q in qs)


def encode_css(tl: Timeline, qs: list[int], xrows: np.ndarray) -> None:
    """Ideal CSS encoding of the state whose X-stabilizer group is rowspace(xrows) (from |0..0>: H on the RREF
    pivots, CX from each pivot to the row's other bits); after the encoding the qubits enter the live set."""
    R, piv = gf2.rref(xrows)
    tl.free("H " + " ".join(str(qs[p]) for p in piv), [qs[p] for p in piv])
    for r, p in zip(R, piv):
        for c in np.nonzero(r)[0]:
            if c != p:
                tl.free(f"CX {qs[p]} {qs[c]}", [qs[p], qs[c]])
    tl.enter(qs)


def input_blocks(tl: Timeline, lay: SyndromeLayout, version: str, refs: list[int], p_init: float) -> None:
    """2ℓ same-orientation Steane blocks (the 7 qubits of ring d = one block), each getting E(p_init) on the
    full-correlator Z̄ (the stage-1 output residual), then one separating TICK."""
    code = lay.code
    g = code.steane_generators()
    for k, d in enumerate(code.rings()):
        qs = lay.phys(code.ring_qubits(d))
        if version == "clifft":
            encode_css(tl, qs, np.vstack([g, np.ones((1, 7), np.uint8)]))   # |+̄>
            tl.free("TPP " + _prod("Z", qs), qs)                             # T̄|+̄> = |0̄> + w|1̄>
        else:
            encode_css(tl, qs, g)                                            # |0̄>
            tl.free(f"H {refs[k]}", [refs[k]])
            for q in qs:
                tl.free(f"CX {refs[k]} {q}", [refs[k], q])                   # logical Bell pair with R_d
    if p_init > 0:
        for d in code.rings():
            tl.free(f"E({p_init}) " + " ".join(f"Z{q}" for q in lay.phys(code.ring_qubits(d))))
    tl.tick()


def final_mpp(tl: Timeline, lay: SyndromeLayout, typ: str) -> list[int]:
    """One type of the noiseless final round: a single MPP line measuring all checks of typ ("X"/"Z"),
    returning the measurement records (indexed by check number). Fixed order: the caller does X first then Z,
    and each MPP is immediately followed by its terminal-difference detectors."""
    code = lay.code
    return tl.mpp([_prod(typ, lay.phys(code.check_support(c))) for c in range(code.nchk)])


def readout_observables(tl: Timeline, lay: SyndromeLayout, version: str, refs: list[int]) -> None:
    """Noiselessly read out each ring's logical and register the observables (ring logical = block logical,
    commutes with all BC checks, no frame fix); all observables are emitted together at the end."""
    code = lay.code
    blocks = code.rings()
    if version == "clifft":
        for d in blocks:
            tl.free("TPP_DAG " + _prod("Z", lay.phys(code.ring_qubits(d))))
        recs = tl.mpp([_prod("X", lay.phys(code.ring_qubits(d))) for d in blocks])
        for k, d in enumerate(blocks):
            tl.observable([recs[k]], f"ring{d}: T-basis readout of block {k} (TPP_DAG Zbar then MPP Xbar); "
                                     "1 = T state failed")
    else:
        rx = tl.mpp([_prod("X", lay.phys(code.ring_qubits(d))) + f"*X{refs[k]}" for k, d in enumerate(blocks)])
        rz = tl.mpp([_prod("Z", lay.phys(code.ring_qubits(d))) + f"*Z{refs[k]}" for k, d in enumerate(blocks)])
        for k, d in enumerate(blocks):
            tl.observable([rx[k]], f"ring{d}: Xbar_ring * X_ref{k} (Bell-pair X correlator); flip alone => residual Zbar")
        for k, d in enumerate(blocks):
            tl.observable([rz[k]], f"ring{d}: Zbar_ring * Z_ref{k} (Bell-pair Z correlator); flip => residual Xbar/Ybar")
    tl.emit_observables()


# ==================================================================================================
# Route-2 boundaries (unlike route 1: the double check measures ∏_r H̄_XY,r, and the reference-qubit Bell
# boundary is projected by it)
# ==================================================================================================
# The three adapters share the same physical step sequence, differing only in the noiseless boundary and T↔S:
#   "clifft"   per ring ideally |+̄>, TPP Z̄ yields T̄|+̄>; at the end TPP_DAG Z̄13 then MPP X̄13, obs r = the
#              T-basis readout of ring r (2ℓ of them).
#   "stim"     S surrogate: per ring |+̄> then SPP Z̄ gives S̄|+̄> = |+ī>; at the end SPP_DAG Z̄13 then MPP X̄13
#              (= reads Ȳ_r), 2ℓ observables. Blind spot: a residual Ȳ_r on a ring does not flip obs (under
#              a true T a Ȳ residual carries failure weight 1/2).
#   "stim_ref" S surrogate with the full absolute physical frame visible (the original 4ℓ−1-bit version lacked
#              ring 0's absolute c₀, and under a true T the global c is physical): each ring forms a Bell pair
#              with a noiseless reference qubit R_r and then SPP Z̄ (stabilizers a_r = Ȳ_rX_{R_r},
#              c_r = Z̄_rZ_{R_r}); a noiseless MPP ∏_r(Ȳ_r X_{R_r}) (call it m0; a product of Bell stabilizers,
#              deterministic = 0, measurement numbering and detector writing unchanged); the check's collection
#              qubits (the merged roots of the three catm3z cat trees, pipe's r1/r2 etc., given by
#              core/double_check) each do one noiseless CX onto all reference qubits (ref_coupler), so the
#              check measures ∏Ȳ·∏X_R (a Bell stabilizer) and each c_r stays deterministic.
#              Observables (4ℓ, sector-separable so decoder sector_matrices.observable_basis can recognize
#              them):
#                obs k      = z_r = X̄13_r Y_{R_r} (= a_r ⊕ c_r, Xbar-type / X-check sector): flips on residual
#                             ∈ {Z̄, Ȳ} (anything with a Z component);
#                obs 2ℓ + k = x_r = Z̄13_r Z_{R_r} (= c_r, Zbar-type / Z-check sector): flips on residual
#                             ∈ {X̄, Ȳ} (anticommuting with Z̄).
#              Frame map: x_r = c_r, z_r = a_r ⊕ c_r; (x, z) = (0,0) I, (0,1) Z̄, (1,0) X̄, (1,1) Ȳ.
#              T-basis readout failure weights: Z̄ → 1, X̄, Ȳ → 1/2.
#              The coupling CX sits in the middle of the collection qubits' active window; the DEM gains twin
#              columns that are "same detectors, differing only in the global c (all x_r flipped)"; that is a
#              bookkeeping artifact of the S surrogate, and before decoding the side after the coupling must be
#              flipped at the DEM level per the L′ rule of checks/twin_gate.py (see that file's documentation
#              and the README section on the route-2 stim_ref absolute frame).
VERSIONS2 = ("clifft", "stim", "stim_ref")


REF_FRAMES = ("abs", "rel")   # reference frame of stim_ref: "abs" = the 4ℓ-bit absolute frame; "rel" = the 4ℓ−1-bit relative frame without the reference-qubit completion, only for the twin-column gate


def input_blocks_route2(tl: Timeline, lay7: SyndromeLayout, version: str, refs: list[int], p_init: float,
                        ref_frame: str = "abs"):
    """2ℓ Steane blocks (a BC7 ring = one block, qubits at their BC13 embedding positions) + E(p_init) Z̄ + one
    separating TICK. Returns the stim_ref version's m0 measurement record (None for the others). stim_ref's
    m0 = noiseless MPP ∏_r(Ȳ_r X_{R_r}): a product of Bell stabilizers, deterministic = 0. ref_frame="rel" instead
    measures ∏_rȲ_r, which is random and leaves Z̄_rZ_R deterministic only relative to ring 0."""
    if ref_frame not in REF_FRAMES:
        raise ValueError(f"ref_frame must be one of {REF_FRAMES}")
    code = lay7.code
    g = code.steane_generators()
    for k, d in enumerate(code.rings()):
        qs = lay7.phys(code.ring_qubits(d))
        if version == "stim_ref":
            encode_css(tl, qs, g)                                            # |0̄>
            tl.free(f"H {refs[k]}", [refs[k]])
            for q in qs:
                tl.free(f"CX {refs[k]} {q}", [refs[k], q])
        else:
            encode_css(tl, qs, np.vstack([g, np.ones((1, 7), np.uint8)]))   # |+̄>
        tl.free(("TPP " if version == "clifft" else "SPP ") + _prod("Z", qs), qs)
    m0 = None
    if version == "stim_ref":     # noiseless ∏(Ȳ X_R) before E(p_init): E's Z̄ must be visible relative to m0 (the check measures ∏Ȳ·∏X_R)
        m0 = tl.mpp([_prod("Y", lay7.data) + ("*" + _prod("X", refs) if ref_frame == "abs" else "")])[0]
    if p_init > 0:
        for d in code.rings():
            tl.free(f"E({p_init}) " + " ".join(f"Z{q}" for q in lay7.phys(code.ring_qubits(d))))
    tl.tick()
    return m0


def ref_coupler(refs: list[int]):
    """stim_ref version's cat roots / accumulators → reference-qubit coupling: returns couple(qs), which gives
    a parallel-slot fill(step) registering one noiseless CX line in that step (each q ∈ qs in turn controls
    all reference qubits; qubits=[] takes no step and adds no noise; the reference qubits themselves are in
    the quiet set). The position is the caller's choice (emission order = registration order; catm3z after
    the step's other operations, pipe before them, both before the step's post-gate noise)."""
    def couple(qs):
        qs = [int(q) for q in qs]
        if not qs:
            return None
        targets = [x for q in qs for r in refs for x in (q, int(r))]
        return lambda s: s.op("CX", targets, [], post=None, pre=None)
    return couple


def readout_route2(tl: Timeline, lay13: SyndromeLayout, version: str, refs: list[int], ref_frame: str = "abs") -> None:
    """Noiselessly read out every ring (a BC13 ring = the embedded Steane ring + 3 Bell pairs) and register
    the observables. ref_frame="rel" (the relative frame, used by
    checks/twin_gate): the 4ℓ−1-bit readout — obs r = Ȳ13_r X_{R_r} (= a_r), and
    obs 2ℓ−1+… = (Z̄13_r Z_{R_r})(Z̄13_0 Z_{R_0}) for r ≥ 1 (= c_r ⊕ c_0); the latter group flips on residual
    ∈ {X̄, Ȳ} (anticommuting with Z̄)."""
    code = lay13.code
    blocks = code.rings()
    ring = [lay13.phys(code.ring_qubits(d)) for d in blocks]
    if version in ("clifft", "stim"):
        for qs in ring:
            tl.free(("TPP_DAG " if version == "clifft" else "SPP_DAG ") + _prod("Z", qs))
        recs = tl.mpp([_prod("X", qs) for qs in ring])
        what = "T-basis readout (TPP_DAG Zbar13 then MPP Xbar13); 1 = T state failed" if version == "clifft" else \
            "S-proxy readout (SPP_DAG Zbar13 then MPP Xbar13 = Ybar13); flips on residual Xbar/Zbar, blind to Ybar"
        for k, d in enumerate(blocks):
            tl.observable([recs[k]], f"ring{d}: {what}")
    elif ref_frame == "rel":
        ry = tl.mpp([_prod("Y", qs) + f"*X{refs[k]}" for k, qs in enumerate(ring)])
        rz = tl.mpp([_prod("Z", qs) + f"*Z{refs[k]}*" + _prod("Z", ring[0]) + f"*Z{refs[0]}"
                     for k, qs in enumerate(ring) if k > 0])
        for k, d in enumerate(blocks):
            tl.observable([ry[k]], f"ring{d}: Ybar13*X_ref{k}; flips on residual Xbar/Zbar of ring {k}")
        for k, d in enumerate(blocks):
            if k > 0:
                tl.observable([rz[k - 1]], f"ring{d}: (Zbar13*Z_ref{k})(Zbar13_ring0*Z_ref0); flips on residual "
                                           f"Xbar/Ybar of ring {k} xor ring 0")
    else:   # stim_ref: the 4ℓ absolute-frame bits (see "route-2 boundaries" in the file header)
        rz = tl.mpp([_prod("X", qs) + f"*Y{refs[k]}" for k, qs in enumerate(ring)])
        rx = tl.mpp([_prod("Z", qs) + f"*Z{refs[k]}" for k, qs in enumerate(ring)])
        for k, d in enumerate(blocks):
            tl.observable([rz[k]], f"ring{d}: Xbar13*Y_ref{k} (frame bit z_{k} = a xor c, a = Ybar13*X_ref, "
                                   f"c = Zbar13*Z_ref); flips on residual Zbar/Ybar of ring {k}")
        for k, d in enumerate(blocks):
            tl.observable([rx[k]], f"ring{d}: Zbar13*Z_ref{k} (frame bit x_{k} = c); flips on residual Xbar/Ybar "
                                   f"of ring {k} (anticommuting with Zbar)")
    tl.emit_observables()
