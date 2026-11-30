"""Twin-column gate and L-prime correction for the stim_ref absolute frame.

Background (core/boundaries.py "route 2 boundaries", README "route 2 stim_ref absolute frame"):
after stim_ref completion to 4l absolute frame bits, the collapsing qubits of the check (the three
merged roots of catm3z, r1/r2 of pipe, the fresh root of seq2) each do one noiseless CX onto all
reference qubits in the middle of their active window. The same physical fault before vs after its
coupling CX is the same fault in a true-T circuit (true T has no reference qubits), but in the S
surrogate it differs by prod_r X_{R_r} (== prod_r Ybar_r, modulo the Bell stabilizers) -- i.e. all
4l frame bits flip together (a global c flip, "gc" below). The DEM therefore gains twin columns
with identical detectors and observables differing only by gc (weight-2 silent, gc-labeled). Under
true T such fault pairs are physically trivial (paired injections: zero-frame failures 0, gc-flip
frames 0.999); the gc label is a bookkeeping artifact.

Why the root cause is not fixable (moving the coupling or changing the classical derivation were
both tried, without success):
  - X_refs on the input side == prod Ybar_r (Bell world); the coupling moment is the label
    boundary, so a fault just before and one just after (related by one gate-equivalent) always
    form a twin pair, wherever the coupling sits. Right after the merged root's RX: an early
    X^{all-cat} (a cat stabilizer) gets labeled gc, producing a weight-1 silent column (worse).
    Right before MX: the physically trivial X_root gets labeled gc, likewise a weight-1 silent
    column.
  - Deriving c0 from the records is impossible: once prod Ybar (carrying no reference qubits) has
    been measured, the coherent information about c0 is gone.
  - Adding a noiseless auxiliary member would need an extra detector, changing the detector count
    (the task requires it unchanged).
So the coupling stays at the established position (catm3z: the step where all three merged roots
have joined the cat, after the step's other operations), and a structured L-prime fix is applied at
the DEM level: within each gc twin group (same detectors, observables differing by gc), the column
on the "after the coupling CX" side has its observables xored with gc to align with the "before"
side (the two columns merge); a silent gc-labeled column (twinned with the implicit identity) whose
fault locations all sit after the coupling has its observables set to 0.
"Which side is after" is decided by circuit position: the instruction index of every fault location
from explain_detector_error_model_errors, compared against the coupling CX's instruction index. All
fault locations of one column must lie on the same side of some coupling, else TwinGateError.

Gate: build the non-decomposed DEM, group by detector set, count groups with "same detectors,
different observables" (groups with empty detectors merge into the implicit identity column); the
group count after the L-prime fix must equal that of the same-parameter stim_ref built before
completion (build_route2(..., _ref_frame="rel")), and no gc twins may remain, else TwinGateError.
No column indices are hardcoded.

Known limitation: L-prime only handles weight-2 twins; the analogous weight-3 combinations (e.g.
{X260X0@t12, X260@t12, X0@t12}, a single column crossing the coupling) can still be labeled
inconsistently after L-prime; the decoder (decoder_soft_output_filter/) builds its DEM from
switch.circuit itself and cannot consume an L-prime-corrected DEM directly, needing a decoder-side
interface (this module only outputs the corrected stim.DetectorErrorModel).

CLI (from the switching/ directory): python checks/twin_gate.py [--l 5] [--rounds13 2] [--check catm3z|single]
  [--p-init P] [--magna]. p_init default = the formal default routes.route1.p_init_default('T')
  (uniform: 3.356e-7), the same value the formal worker uses (run/route2_magna.Route2Bundle calls
  twin_gate with the params' p_init); --p-init 0 is a control only. With p_init > 0, one ambiguous
  group remains after L-prime (the 2l E(p_init) Zbar_r sharing the layer-2 check-root detector),
  giving groups_lprime_outside_postselect = 0 (ambiguous groups containing no layer <= 3 detector;
  Route2Bundle requires 0). The twin_gate() function itself still defaults p_init to 0 (callers
  pass it explicitly).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checks.distance import signatures  # noqa: E402


class TwinGateError(AssertionError):
    """The twin-column gate failed."""


def _bits(x: int) -> list[int]:
    return [i for i in range(x.bit_length()) if (x >> i) & 1]


def _column_dem(d: int, o: int, p: float = 1e-3):
    import stim
    m = stim.DetectorErrorModel()
    m.append("error", [p], [stim.target_relative_detector_id(i) for i in _bits(d)]
             + [stim.target_logical_observable_id(i) for i in _bits(o)])
    return m


def obs_groups(sig: dict) -> dict[int, set[int]]:
    """{detector bitmask: set of observable bitmasks}; the empty-detector group merges with the
    implicit identity column (observables 0)."""
    g: dict[int, set[int]] = {}
    for (d, o) in sig:
        g.setdefault(d, set()).add(o)
    if 0 in g:
        g[0].add(0)
    return g


def ambiguous_groups(sig: dict) -> list[int]:
    """Groups with "same detectors, different observables" (detector bitmasks, ascending)."""
    return sorted(d for d, os_ in obs_groups(sig).items() if len(os_) >= 2)


def lprime_groups_outside(dem_or_sig, detector_layer, max_layer: int) -> list[int]:
    """The ambiguous groups containing no detector of layer <= max_layer (detector bitmask list).
    Such groups can appear alone in shots accepted by the hard postselection, leaving the frame
    ambiguous; the route 2 formal workers (T: route2_magna.Route2Bundle; Y: the x XOR z variant of
    route2_stim.Route2YBundle) require this to be empty."""
    sig = dem_or_sig if isinstance(dem_or_sig, dict) else signatures(dem_or_sig)
    ps = 0
    for i, lay in enumerate(detector_layer):
        if int(lay) <= max_layer:
            ps |= 1 << i
    return [d for d in ambiguous_groups(sig) if not d & ps]


def gc_twins(sig: dict, gc: int) -> list[tuple[int, int, int]]:
    """gc twins (detectors, observables o, o XOR gc) with o < o XOR gc; for empty detectors o may
    be the implicit 0 (identity)."""
    out = []
    for d, os_ in obs_groups(sig).items():
        for o in sorted(os_):
            if (o ^ gc) in os_ and o < (o ^ gc):
                out.append((d, o, o ^ gc))
    return out


def coupling_points(circuit, ref_coupling: dict) -> list[dict]:
    """Locations of the coupling CXs: [{offset: top-level instruction index, lo/hi: index range of
    the coupling pairs within that instruction's target pairs [lo, hi), qubits: collapsing qubits
    coupled here}]. stim merges adjacent same-name gates into one instruction (catm3z's coupling is
    merged after the step's other CXs, pipe's before), so pairs are found as (collapsing qubit,
    reference qubit) pairs."""
    import stim
    if any(isinstance(x, stim.CircuitRepeatBlock) for x in circuit):
        raise TwinGateError("circuit contains a REPEAT block; instruction-index comparison does not apply")
    qs, refs = set(ref_coupling["qubits"]), set(ref_coupling["refs"])
    out, seen = [], set()
    for i, inst in enumerate(circuit):
        if inst.name != "CX":
            continue
        t = [x.value for x in inst.targets_copy()]
        prs = list(zip(t[0::2], t[1::2]))
        idx = [j for j, (a, b) in enumerate(prs) if a in qs and b in refs]
        if not idx:
            continue
        lo, hi = idx[0], idx[-1] + 1
        if idx != list(range(lo, hi)):
            raise TwinGateError(f"coupling pairs in instruction {i} are not contiguous")
        here = sorted({prs[j][0] for j in idx})
        if seen & set(here):
            raise TwinGateError(f"coupling CX of collapsing qubits {sorted(seen & set(here))} appears twice")
        seen |= set(here)
        out.append(dict(offset=i, lo=lo, hi=hi, qubits=here))
    if seen != qs:
        raise TwinGateError(f"no coupling CX found for collapsing qubits {sorted(qs - seen)}")
    return out


def coupling_offsets(circuit, ref_coupling: dict) -> list[int]:
    return [c["offset"] for c in coupling_points(circuit, ref_coupling)]


def _apply(x, z, name, t, pairs_range=None, backward=False):
    """Apply one instruction to the (x, z) frame (Pauli propagation only, phases ignored). Returns
    False if the backward pass crossed a reset acting on a supported qubit."""
    if name == "CX" or name == "CZ":
        prs = [(t[2 * j], t[2 * j + 1]) for j in range(len(t) // 2)]
        if pairs_range is not None:
            prs = prs[pairs_range[0]:pairs_range[1]]
        if backward:
            prs = prs[::-1]
        for a, b in prs:
            if a is None or b is None:                    # classically controlled gate on a rec: no propagation
                continue
            if name == "CX":
                x[b] ^= x[a]
                z[a] ^= z[b]
            else:
                z[a] ^= x[b]
                z[b] ^= x[a]
    elif name == "H":
        for q in t:
            x[q], z[q] = z[q], x[q]
    elif name in ("S", "S_DAG"):
        for q in t:
            z[q] ^= x[q]
    elif name in ("R", "RX", "MR", "MRX"):
        for q in t:
            if backward and (x[q] or z[q]):
                return False
            x[q] = z[q] = 0
    return True


def _targets(inst):
    return [None if (v.is_measurement_record_target or v.is_sweep_bit_target) else v.value
            for v in inst.targets_copy()]


def location_side(circuit, offset: int, pauli: dict, cp: dict) -> str | None:
    """The "sensitive side" of a fault location relative to a coupling point cp: if the fault is
    before the coupling, propagate forward to the coupling moment; an odd number of X components on
    the collapsing qubits here => "before" (the coupling turns it into X_refs, i.e. gc); if after,
    propagate backward to just after the coupling; odd X count => "after" (its "pre-coupling
    equivalent fault" carries an extra gc); otherwise None (unrelated to this coupling).
    pauli = {qubit: "X"/"Y"/"Z"}."""
    n = circuit.num_qubits
    x, z = [0] * n, [0] * n
    for q, p in pauli.items():
        x[q] = int(p in "XY")
        z[q] = int(p in "YZ")
    c = cp["offset"]
    if offset < c:
        for i in range(offset + 1, c):
            inst = circuit[i]
            _apply(x, z, inst.name, _targets(inst))
        inst = circuit[c]
        _apply(x, z, "CX", _targets(inst), (0, cp["lo"]))
        side = "before"
    elif offset > c:
        for i in range(offset - 1, c, -1):
            inst = circuit[i]
            if not _apply(x, z, inst.name, _targets(inst), backward=True):
                return None
        inst = circuit[c]
        t = _targets(inst)
        _apply(x, z, "CX", t, (cp["hi"], len(t) // 2), backward=True)
        side = "after"
    else:
        raise TwinGateError("fault location on the same instruction as the coupling CX")
    return side if sum(x[q] for q in cp["qubits"]) % 2 else None


def column_locations(circuit, cols: list[tuple[int, int]]) -> dict[tuple[int, int], list[tuple[int, dict]]]:
    """All circuit fault locations per column (detectors, observables): [(top-level instruction
    index, {qubit: Pauli})] (locations flipping only measurements carry an empty Pauli)."""
    import stim
    filt = stim.DetectorErrorModel()
    for d, o in cols:
        filt += _column_dem(d, o)
    ex = circuit.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=False)
    out: dict = {}
    for e in ex:
        d = o = 0
        for t in e.dem_error_terms:
            v = t.dem_target
            if v.is_relative_detector_id():
                d |= 1 << v.val
            elif v.is_logical_observable_id():
                o |= 1 << v.val
        out[(d, o)] = [(loc.stack_frames[0].instruction_offset,
                        {t.gate_target.value: ("X" if t.gate_target.is_x_target else "Y" if t.gate_target.is_y_target
                                               else "Z") for t in loc.flipped_pauli_product})
                       for loc in e.circuit_error_locations]
    for c in cols:
        if not out.get(c):
            raise TwinGateError(f"no circuit fault locations found for column {c}")
    return out


def _column_side(circuit, locs, cp) -> str | None:
    sides = {location_side(circuit, off, pl, cp) for off, pl in locs if pl}
    sides.discard(None)
    if len(sides) > 1:
        raise TwinGateError(f"fault locations of one column straddle coupling {cp['offset']} (sensitive locations on both sides)")
    return sides.pop() if sides else None


def lprime_flips(circuit, sig: dict, gc: int, ref_coupling: dict) -> list[dict]:
    """Decide which side of each gc twin group to flip, by circuit position. Returns
    [{det, obs_after, obs_before, coupling}]: the obs_after column is relabeled obs_before
    (= obs_after XOR gc). Side decision (location_side): only fault locations "sensitive" to the
    coupling count (odd X components on the collapsing qubits at the coupling moment, propagated
    forward/backward); locations unrelated to the coupling (data faults merged into the same
    column, etc.) do not participate. Each twin group must have exactly one column sensitive-side
    "before" and the other "after" (when a silent gc column pairs with the implicit identity, the
    silent column must be "after"), else TwinGateError."""
    cps = coupling_points(circuit, ref_coupling)
    tw = gc_twins(sig, gc)
    cols = sorted({(d, o) for d, a, b in tw for o in (a, b) if (d, o) in sig})
    locs = column_locations(circuit, cols) if cols else {}
    flips = []
    for d, a, b in tw:
        la, lb = locs.get((d, a)), locs.get((d, b))
        hit = None
        for cp in cps:
            sa = _column_side(circuit, la, cp) if la is not None else "before"     # implicit identity = the "before" side
            sb = _column_side(circuit, lb, cp) if lb is not None else "before"
            if {sa, sb} == {"before", "after"}:
                hit = (cp, a if sa == "after" else b, b if sa == "after" else a)
                break
        if hit is None:
            raise TwinGateError(f"twin group det={d:#x} (observables {a:#x} / {b:#x}) has no decidable before/after coupling sides")
        cp, o_aft, o_bef = hit
        if (d, o_aft) not in sig:
            raise TwinGateError(f"twin group det={d:#x}: the after-coupling side is the implicit identity; L-prime cannot flip it")
        flips.append(dict(det=d, obs_after=o_aft, obs_before=o_bef, coupling=cp["offset"]))
    return flips


def apply_lprime(dem, flips: list[dict]):
    """Returns the L-prime-corrected stim.DetectorErrorModel (non-decomposed DEM rows with their
    observable targets rewritten; all other rows unchanged)."""
    import stim
    fmap = {(f["det"], f["obs_after"]): f["obs_before"] for f in flips}
    out = stim.DetectorErrorModel()
    for inst in dem.flattened():
        if inst.type != "error":
            out.append(inst)
            continue
        ts = inst.targets_copy()
        d = o = 0
        for t in ts:
            if t.is_relative_detector_id():
                d |= 1 << t.val
            elif t.is_logical_observable_id():
                o |= 1 << t.val
        if (d, o) not in fmap:
            out.append(inst)
            continue
        no = fmap[(d, o)]
        if d == 0 and no == 0:
            continue                                      # silent gc column relabeled identity: drop the row
        out.append("error", inst.args_copy(), [stim.target_relative_detector_id(i) for i in _bits(d)]
                   + [stim.target_logical_observable_id(i) for i in _bits(no)])
    return out


def twin_gate(**build_kw) -> dict:
    """The twin-column gate. build_kw goes to build_route2 (p, l, rounds13, check, etc.; version is
    fixed to stim_ref, p_init defaults to 0). Returns a summary dict (the L-prime DEM included
    under "dem_lprime"); raises TwinGateError on failure."""
    from routes.route2 import build_route2
    kw = dict(p=1e-3, p_init=0.0, coords=False)
    kw.update(build_kw)
    sw = build_route2(version="stim_ref", **kw)
    rel = build_route2(version="stim_ref", _ref_frame="rel", **kw)
    rc = sw.params.get("ref_coupling")
    if rc is None:
        raise TwinGateError("this circuit has no stim_ref absolute-frame coupling")
    if sw.num_detectors != rel.num_detectors:
        raise TwinGateError(f"detector count changed: {rel.num_detectors} -> {sw.num_detectors}")
    gc = (1 << sw.num_observables) - 1
    dem = sw.circuit.detector_error_model(decompose_errors=False)
    sig = signatures(dem)
    sig0 = signatures(rel.circuit.detector_error_model(decompose_errors=False))
    g0, g1 = ambiguous_groups(sig0), ambiguous_groups(sig)
    flips = lprime_flips(sw.circuit, sig, gc, rc)
    dem2 = apply_lprime(dem, flips)
    sig2 = signatures(dem2)
    g2 = ambiguous_groups(sig2)
    left = gc_twins(sig2, gc)
    from routes.route2 import POSTSELECT_LAYERS
    res = dict(build=kw, num_detectors=sw.num_detectors, num_observables=sw.num_observables,
               ref_coupling={k: v for k, v in rc.items()}, coupling_offsets=coupling_offsets(sw.circuit, rc),
               groups_orig=len(g0), groups_abs=len(g1), gc_twins=len(gc_twins(sig, gc)),
               silent_gc=sum(1 for f in flips if f["det"] == 0), groups_lprime=len(g2), gc_twins_lprime=len(left),
               groups_lprime_outside_postselect=len(lprime_groups_outside(sig2, sw.detector_layer, POSTSELECT_LAYERS)),
               flips=[{k: (hex(v) if k in ("det", "obs_after", "obs_before") else v) for k, v in f.items()} for f in flips],
               twin_mass=sum(sig[(f["det"], f["obs_after"])] * (sig.get((f["det"], f["obs_before"]), 1.0))
                             for f in flips))
    res["dem_lprime"] = dem2
    if len(g2) != len(g0) or left:
        raise TwinGateError(f"twin-column gate failed: {len(g0)} groups original, {len(g1)} completed, "
                            f"{len(g2)} after L-prime, {len(left)} gc twins left")
    return res


def relative_view(sig: dict, l: int) -> dict:
    """Absolute-frame signatures -> relative-frame (_ref_frame="rel") signatures (a_r = z_r XOR x_r at
    bit r; d_k = x_k XOR x_0 at bit 2l + k - 1, k >= 1), same-key probabilities combined as
    independent XORs. For tests checking "completion only adds the gc degree of freedom"."""
    R = 2 * l
    out: dict = {}
    for (d, o), p in sig.items():
        z, x = o & ((1 << R) - 1), o >> R
        a = z ^ x
        dd = 0
        for k in range(1, R):
            dd |= (((x >> k) ^ x) & 1) << (k - 1)
        key = (d, a | (dd << R))
        q = out.get(key, 0.0)
        out[key] = q + p - 2 * q * p
    return {k: v for k, v in out.items() if k != (0, 0)}


# --------------------------------------------------------------------------------------------------
# magna true-T cross-check (p = 0; injections written as Pauli gates)
# --------------------------------------------------------------------------------------------------

_MAGNA_OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12,
               "max_terms": 4096, "history_sampler": "affine_support"}


def _first_pauli(circuit, d: int, o: int):
    """First pure-Pauli fault location of column (d, o): (tick, top-level instruction index,
    ["X 260", ...])."""
    ex = circuit.explain_detector_error_model_errors(dem_filter=_column_dem(d, o), reduce_to_one_representative_error=False)
    for e in ex:
        for loc in e.circuit_error_locations:
            if loc.flipped_measurement is not None:
                continue
            pl = [f"{'X' if t.gate_target.is_x_target else 'Y' if t.gate_target.is_y_target else 'Z'} "
                  f"{t.gate_target.value}" for t in loc.flipped_pauli_product]
            if pl:
                return loc.tick_offset, loc.stack_frames[0].instruction_offset, pl
    raise TwinGateError(f"column ({d:#x}, {o:#x}) has no pure-Pauli fault location")


def _insert_after_tick_line(lines: list[str], tick: int, anchor: str, new: list[str]) -> list[str]:
    """Inserts new after the first line of tick segment `tick` (TICK-delimited) that starts with
    anchor and whose targets include the injected qubits."""
    qs = {int(x.split()[1]) for x in new}
    seg = 0
    for i, x in enumerate(lines):
        if x == "TICK":
            seg += 1
            continue
        if seg == tick and x.startswith(anchor):
            ts = {int(v) for v in x.split()[1:] if v.lstrip("-").isdigit()}
            if qs <= ts:
                return lines[:i + 1] + new + lines[i + 1:]
    raise TwinGateError(f"no {anchor} line containing {sorted(qs)} found in tick segment {tick}")


def magna_twin_check(flip: dict, shots: int = 200, seed: int = 7, **build_kw) -> dict:
    """For one gc twin group: at p=0, true T (clifft -> magna), inject both columns' first Pauli
    faults simultaneously, postselect on layer <= 3, and read the T-state failure rate under a
    fixed frame (zero frame / global c-flip frame); in the S world (stim_ref, p=0, injections
    written as *_ERROR(1)) read the pair's observable label and compare with the post-L-prime label
    (always 0). Expected: acceptance 1, zero-frame failures 0, gc-flip-frame failures 1 - 2^{-2l};
    the S-world original label = gc."""
    import numpy as np
    import stim
    import magna
    sys.path.insert(0, str(ROOT.parent / "magna_accel"))
    from to_magna import convert
    from routes.route2 import build_route2
    kw = dict(p=1e-3, p_init=0.0, coords=False)
    kw.update(build_kw)
    sw = build_route2(version="stim_ref", **kw)                         # fault locations (p=1e-3 noise lines)
    cl = build_route2(version="clifft", **kw)
    l = kw.get("l", 5)
    nr = 2 * l
    pair = [(flip["det"], flip["obs_after"]), (flip["det"], flip["obs_before"])]
    locs = [_first_pauli(sw.circuit, d, o) for d, o in pair if not (d == 0 and o == 0)]
    S = str(sw.circuit).splitlines()
    CL = cl.circuit.splitlines()

    def strip(lines):
        import re
        noise = ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR", "Y_ERROR", "PAULI_CHANNEL", "E(", "CORRELATED_ERROR",
                 "ELSE_CORRELATED")
        return [re.sub(r"^(M|MX|MY|MR|MRX|MPP|R|RX)\([^)]*\)", r"\1", x) for x in lines
                if not (x.startswith(noise) and "_ERROR(1) " not in x)]

    def anchor_line(tick, off):
        return str(sw.circuit[off]).split()[0].split("(")[0]

    refs = sorted(sw.params["ref_coupling"]["refs"])           # non-default variants place reference qubits before the accumulators: clifft qubit numbers shift down by nref

    def to_cl(pauli: str) -> str:
        g, q = pauli.split()
        q = int(q)
        if q in refs:
            raise TwinGateError("fault on a reference qubit (reference qubits should be noiseless)")
        return f"{g} {q - len(refs) if q > refs[-1] else q}"

    cl2, s2 = CL, S
    for tick, off, pl in locs:
        a = anchor_line(tick, off)
        cl2 = _insert_after_tick_line(cl2, tick, a, [to_cl(x) for x in pl])
        s2 = _insert_after_tick_line(s2, tick, a, [f"{p.split()[0]}_ERROR(1) {p.split()[1]}" for p in pl])
    # S world: p=0 + injections
    sc = stim.Circuit("\n".join(strip(s2)))
    det, obs = sc.compile_detector_sampler(seed=seed).sample(8, separate_observables=True)
    layer = np.asarray(sw.detector_layer)
    le3 = list(np.flatnonzero(layer <= 3))
    s_obs = sorted({int(sum(int(b) << i for i, b in enumerate(r))) for r in obs})
    s_le3 = bool(det[:, layer <= 3].any())
    # true T: fixed frames
    clines = strip(cl2)
    ro = [i for i, x in enumerate(clines) if x.startswith("TPP_DAG")][-nr:]
    rings = [[int(t[1:]) for t in clines[i].split()[1].split("*")] for i in ro]

    def run(frame):
        reg = magna.ControllerRegistry()
        reg.register("fix", lambda bits, config: tuple(frame), version="twin")
        ins = ["CONTROL[fix] det[0] -> " + " ".join(f"ctrl[{j}]" for j in range(2 * nr))]
        for k, qs in enumerate(rings):
            ins += [f"CX ctrl[{2 * k}] {q}" for q in qs] + [f"CZ ctrl[{2 * k + 1}] {q}" for q in qs]
        txt = convert("\n".join(clines[:ro[0]] + ins + clines[ro[0]:]) + "\n", le3)
        comp = magna.compile_circuit(magna.parse_circuit(txt, controllers=reg),
                                     task={"schema_version": 1, "error_observables": list(range(nr))},
                                     options=dict(_MAGNA_OPTS))
        rr = magna.run(comp, shots=shots, seed=seed)
        if rr["status"] != "complete":
            return dict(status=rr["status"])
        return dict(acc=rr["estimates"]["acceptance"], err=rr["estimates"]["conditional_error"])

    zero = [0] * (2 * nr)
    gflip = [1] * (2 * nr)                                              # per ring (x, z) = (1, 1): the global c flip
    return dict(locs=[dict(tick=t, offset=o, pauli=p) for t, o, p in locs],
                sworld_obs=[hex(x) for x in s_obs], sworld_le3_fired=s_le3,
                sworld_label_is_gc=s_obs == [(1 << (4 * l)) - 1], label_after_lprime=0,
                magna_zero=run(zero), magna_gflip=run(gflip), shots=shots)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--l", type=int, default=5)
    ap.add_argument("--rounds13", type=int, default=2)
    ap.add_argument("--check", default="catm3z")
    ap.add_argument("--schedule", default=None, help="schedule of the non-default check variants (not passed for catm3z)")
    ap.add_argument("--magna", action="store_true", help="also run the magna true-T cross-check on the first twin group")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--noise", choices=("uniform",), default="uniform", help="noise model (uniform only)")
    ap.add_argument("--p-init", type=float, default=None,
                    help="input E(p_init) (default = the formal default routes.route1.p_init_default('T', noise): "
                         "uniform 3.356e-7, the same value the formal worker uses; --p-init 0 as a control only)")
    a = ap.parse_args(argv)
    from routes.route1 import p_init_default
    p_init = p_init_default("T", a.noise) if a.p_init is None else a.p_init
    kw = dict(l=a.l, rounds13=a.rounds13, p_init=p_init)
    if a.check != "catm3z":
        kw["check"] = a.check
    if a.schedule is not None:
        kw["schedule"] = a.schedule
    r = twin_gate(**kw)
    r.pop("dem_lprime")
    if a.magna and r["flips"]:
        f = {k: (int(v, 16) if k in ("det", "obs_after", "obs_before") else v) for k, v in r["flips"][0].items()}
        r["magna"] = magna_twin_check(f, shots=a.shots, **kw)
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
