# -*- coding: utf-8 -*-
"""Worker for route-2 formal batches: magna true-T sampling + an external controller (Relay hard frame +
forced-gap soft filtering), persisted per shot.

Architecture:
  Each chunk is one magna run (single-threaded; the RNG of chunk i is random.Random(seed + i); multiple chunks
  run in parallel across run_formal's worker processes). The circuit is the true-T text of
  build_route2(version="clifft"), with
      CONTROL[dec] det[0..nd−1] -> ctrl[0..4ℓ−1]
  inserted before the final 2ℓ TPP_DAG rows (the T-basis readout); for ring k: CX ctrl[2k] <the 13 bits of
  ring k> and CZ ctrl[2k+1] <the same bits>; to_magna.convert then rewrites the TPP and appends POSTSELECT (the
  layer <= 3 detectors). magna calls the controller exactly once per shot (including the shots discarded by
  postselection):
    1. any layer <= 3 detector triggers -> the zero frame is returned (the shot is discarded by POSTSELECT;
       min-layer is fixed at 3, W is not scanned);
    2. otherwise SoftOutputDecoder (Relay fast backend, run-level seed = --seed, seeded per syndrome) decodes on
       the L′ DEM: the 4ℓ bits of predicted are the stim_ref absolute frame (bit r < 2ℓ: z_r, the residual
       includes a Z̄ component; bit 2ℓ + r: x_r, includes an X̄ component), the control bits are ctrl[2r] = x_r
       (acting as X̄_r) and ctrl[2r+1] = z_r (acting as Z̄_r); the same decode call yields the forced-gap soft
       quantities (gap, g_eff, g_eff_aug, etc., same conventions as route 1: two-sector forced gap + augmented
       candidates + the iteration penalty c = 2.4), logged in call order.
  tau only decides acceptance and never changes the frame, so a single run suffices to sweep all tau at
  settlement.
  The task's sample_records exclude the final 2ℓ T-basis readout records, so magna's per-shot error is the exact
  conditional probability of "any ring fails" given that shot's history (accepted shots; 0 for rejected ones),
  and settlement averages over it (method A*).
  Per-ring quantities: instead of writing error_observables, the worker performs the same "record-success"
  lowering (magna._native.lower_record_success: the parity of every OBSERVABLE_INCLUDE(r) is written into one
  output bit o_r, the target being all zeros), then declares 2ℓ observables Z_{o_r} on the same task - within
  the same sample (the same history) magna then provides both the block-level error (bitwise identical to the
  error_observables writing: acceptance / error / sampled_records / weight measured bitwise identical) and the
  moments m_r = ⟨Π_acc Z_{o_r}⟩, so the exact conditional failure probability of ring r is
  (acceptance − m_r)/2 (= the probability that ring r's T-basis readout fails = that ring's marginal 1 − F_r,
  corresponding to route 1's per_ring_weighted). The chunk stores fail_prob_rings (n, 2ℓ). The block-level
  fail_prob (any ring fails) is >= max_r and <= Σ_r (verified per shot).
  Cost: ℓ=5 r7 uniform, a 500-shot chunk takes about 1.17x single-chunk CPU (the magna segment about 5x, but
  only ~5% of the chunk; Relay + soft filtering unchanged).
  Alignment checks (any mismatch raises Route2AlignmentError): exactly one callback per shot (decoder_calls == 1
  and the log gains exactly one entry); all detectors recomputed from magna's sampled_records via the circuit's
  DETECTOR definitions must equal the bits received by the callback bitwise; magna's acceptance must be 0/1 and
  equal "no layer <= 3 trigger"; the error of a rejected shot must be 0; the weight of the physical sample must
  be 1 (weight_scientific = (m, e), i.e. m·2^e).

Why the sector projection (forced gap) is built on the layer >= 4 sub-DEM:
  the route-2 stim_ref absolute frame is not CSS-separable at layers 2-3 (the check and the first BC13 round's
  interface anchor) - the paired columns of a global c flip (gc = ∏Ȳ, Y-type, all 4ℓ bits flipped) are
  distinguished in the full DEM by the other sector's detectors, but after projecting by detector_basis they
  become weight-2 undetectable pairs of "same-sector detectors, sector observable difference all ones" (ℓ=5 r7:
  sector 0 has 11 and sector 1 has 5 ambiguous groups, all involving layer-2/3 detectors, mostly such complement
  pairs); the forced_i subproblem pins only bit i and leaves the other bits free, so every shot's gap is capped
  at about 13.6 nat by these pairs (cheapest pair 4.0e-4 × 3.19e-3). The full DEM after L′ has no such pairs.
  Accepted shots have all layer <= 3 detectors at zero, so columns that trigger them alone cannot occur; the
  soft filter therefore runs on the "sub-DEM": keep only columns whose detectors are all at layers >= 4, with
  sector rows = layers >= 4 intersected with the sector (SoftOutputDecoder(dem=L′ DEM, sector_det_mask=layer >
  3)). For ℓ=5 r7 the two sector sub-DEMs have 5590 columns each, with no ambiguous groups and no dangling
  columns. The hard frame is still produced by Relay on the full L′ DEM (including the layer <= 3 detectors).
  The sub-DEM drops the column combinations that "pairwise cancel at layers <= 3"; when a true error contains
  such a combination, the same-subproblem may have no solution -> decode_ok = False -> g_eff = −inf (rejected at
  any finite tau; conservative).

Relay-BP seven parameters (the BC(5,13) column of paper Table V; see RELAY_PARAMS_STATUS):
  RELAY_KWARGS_ROUTE2 = alpha 0.85, gamma0 0.2, gamma_dist_interval (−0.24, 0.48), pre_iter 60, num_sets 500,
  set_max_iter 60, stop_nconv 5; the T worker (this file) and the Y worker (run/route2_stim.py) share them.
  run_formal writes the seven parameters into manifest params.relay_kwargs when creating a batch and the worker
  reads them from params (relay_kwargs(P)); a manifest without them is refused rather than given the current
  constants; RELAY_PARAMS_STATUS starts with "final:".
  The soft iteration penalty c = 2.4 (same value as route 1; AUG_C_STATUS).

Depends only on in-repo modules; magna has Linux cp313 and Windows cp313 wheels under vendor/magna/wheels/
(selected per platform, see MAGNA_WHEELS); an import failure is reported by run_formal before any directory is
created (exit 2).
"""
from __future__ import annotations

import hashlib
import random
import re
import sys
import time
from pathlib import Path
from types import MappingProxyType

import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent                                   # switching/
CODE_ROOT = MODULE_ROOT.parent                              # repository root
for _p in (MODULE_ROOT, CODE_ROOT / "decoder_soft_output_filter", CODE_ROOT / "magna_accel"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: hard-postselection layer (= routes.route2.POSTSELECT_LAYERS; route 2 fixes it at 3, W is not scanned)
ROUTE2_MIN_LAYER = 3
#: checks supporting the absolute frame (the abs restriction of build_route2): catm3z (formal, ℓ=5);
#: single (pipe, only a small test example)
ROUTE2_CHECKS = ("catm3z", "single")
#: formal checks: Route2Bundle hard-requires for them that all ambiguous groups remaining after L′ contain a
#: layer <= 3 detector (single only counts)
ROUTE2_FORMAL_CHECKS = ("catm3z",)

# ---------------------------------------------------------------------------------------------
# Relay-BP seven parameters (paper Table V, BC(5,13) column)
# ---------------------------------------------------------------------------------------------
#: The Relay-BP parameters for route 2 (shared by T/Y). run_formal.resolve_relay_params(route=2) takes them into
#: manifest params.relay_kwargs; the worker reads them only from params.
RELAY_KWARGS_ROUTE2 = MappingProxyType({
    "alpha": 0.85, "gamma0": 0.2, "gamma_dist_interval": (-0.24, 0.48), "num_sets": 500,
    "pre_iter": 60, "set_max_iter": 60, "stop_nconv": 5,
})
#: Runtime manifest data written into every route-2 manifest; resumed batches must carry the same string.
RELAY_PARAMS_STATUS = "final: route-2 BC(5,13) production parameters (paper Table V; shared by T/Y)"
AUG_C_STATUS = "c = 2.4 (same value as route 1)"

#: magna compile options (same as checks/twin_gate._MAGNA_OPTS; the exact-conditional-probability sampling
#: method)
MAGNA_OPTIONS = MappingProxyType({"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12,
                                  "max_terms": 4096, "history_sampler": "affine_support"})
MAGNA_DIST = "magna-quantum"
EXPECTED_MAGNA_VERSION = "0.1.0+bc.selmany1"
#: platform -> vendored wheel (relative to the repository root; cp313 is the supported CPython, see
#: requirements/). The Windows build is cross-compiled and
#: passed the acceptance suite under Wine and on a real Windows 11 machine; run
#: magna_accel/tests/platform_acceptance.py on the sampling machine before starting a batch.
MAGNA_WHEELS = MappingProxyType({
    ("linux", "cp313"): "vendor/magna/wheels/"
                        "magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
    ("win32", "cp313"): "vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl",
})


def magna_wheel() -> str | None:
    """The vendored magna wheel matching this platform (relative to the repository root); None when there is
    none."""
    return MAGNA_WHEELS.get((sys.platform, f"cp{sys.version_info.major}{sys.version_info.minor}"))
CTRL_NAME = "dec"
#: chunk npz fields (n = the chunk's shot count; na = the accepted count)
CHUNK_FIELDS = ("first_layer", "accepted", "decoded", "frame", "g_eff", "gap", "g_eff_aug", "gap_aug", "q_balanced",
                "converged", "iterations", "decode_ok", "fail_prob", "fail_prob_rings", "weight", "relay_cpu_s",
                "soft_cpu_s", "acc_dets_packed")
#: per-shot timing fields (not bitwise identical across same-seed reruns; all other fields are bitwise
#: identical for a given seed across any workers / resumes)
NONDETERMINISTIC_FIELDS = ("relay_cpu_s", "soft_cpu_s")


class MagnaUnavailable(RuntimeError):
    """magna (the patched magna_quantum) is not installed or fails to import."""


class Route2AlignmentError(AssertionError):
    """magna's per-shot results do not match the controller callback log."""


# =====================================================================================
# magna environment
# =====================================================================================
def magna_installed() -> tuple[str | None, str | None, str | None]:
    """(distribution version, sha256 of the installed native extension _native*.so/.pyd, import failure
    reason). Never raises."""
    try:
        import magna
    except Exception as e:                       # noqa: BLE001 (ImportError, a missing .so dependency, etc. are all reported)
        return None, None, f"{type(e).__name__}: {e}"
    from importlib.metadata import PackageNotFoundError, version
    try:
        ver = version(MAGNA_DIST)
    except PackageNotFoundError:
        ver = None
    pkg = Path(magna.__file__).resolve().parent
    exts = sorted(list(pkg.glob("_native*.so")) + list(pkg.glob("_native*.pyd")))
    sha = hashlib.sha256(exts[0].read_bytes()).hexdigest() if exts else None
    return ver, sha, None


def require_magna() -> None:
    ver, _, err = magna_installed()
    if err is not None:
        raise MagnaUnavailable(
            f"route 2 requires magna ({MAGNA_DIST} {EXPECTED_MAGNA_VERSION}); import failed: {err}. "
            f"Vendored wheel for this platform: {magna_wheel() or 'none (only Linux cp313 and Windows cp313 are provided)'} "
            "(installation: magna_accel/README.md; on Windows run magna_accel/tests/platform_acceptance.py after installing)")
    if ver != EXPECTED_MAGNA_VERSION:
        raise MagnaUnavailable(f"magna version {ver} != {EXPECTED_MAGNA_VERSION} (patched wheel: {magna_wheel()})")


# =====================================================================================
# Circuit
# =====================================================================================
def build_kwargs(P: dict) -> dict:
    """params -> the keywords of build_route2 (version is given by the caller; coords=False as in
    twin_gate)."""
    check = P["check"]
    if check not in ROUTE2_CHECKS:
        raise ValueError(f"route 2 check must be one of {ROUTE2_CHECKS} (the absolute frame supports only these two)")
    kw = dict(p=float(P["p"]), p_init=float(P["p_init"]), l=int(P["l"]), rounds13=int(P["rounds"]), coords=False)
    if P.get("noise", "uniform") != "uniform":   # uniform is not passed (the keyword list stays verbatim as before; the twin-gate summary's build field is unchanged)
        kw["noise"] = P["noise"]
    if check != "catm3z":
        kw["check"] = check                      # single: schedule defaults to pipe (the absolute frame supports only pipe)
    return kw


_MEAS_GATES = {"M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ", "MPP"}


def detector_records(text: str) -> tuple[list[list[int]], int]:
    """Circuit text (no REPEAT) -> (the list of absolute measurement indices of every detector, the total
    number of measurements). Each target of M/MX/MY/MR*/MPP counts as one record (one target of MPP = one
    Pauli product); rec[-k] of DETECTOR becomes "the measurement total at that time - k"."""
    recn = 0
    dets: list[list[int]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        head, _, body = s.partition(" ")
        gate = head.split("(", 1)[0]
        if gate == "REPEAT":
            raise ValueError("detector_records does not handle REPEAT")
        if gate in _MEAS_GATES:
            recn += len(body.split())
        elif gate == "DETECTOR":
            dets.append([recn + int(m) for m in re.findall(r"rec\[(-\d+)\]", body)])
    return dets, recn


def _ring_qubits_clifft(lines: list[str], nring: int) -> tuple[list[int], list[list[int]]]:
    """The line numbers of the final 2ℓ TPP_DAG rows of the clifft text (the T† before the T-basis readout)
    and the bits of each ring."""
    ro = [i for i, x in enumerate(lines) if x.startswith("TPP_DAG ")][-nring:]
    if len(ro) != nring or ro != list(range(ro[0], ro[0] + nring)):
        raise ValueError("cannot find 2ℓ consecutive TPP_DAG rows at the end of the clifft text")
    rings = []
    for i in ro:
        toks = lines[i].split()
        if len(toks) != 2 or not all(t.startswith("Z") for t in toks[1].split("*")):
            raise ValueError(f"TPP_DAG row has an unexpected format: {lines[i][:80]}")
        rings.append([int(t[1:]) for t in toks[1].split("*")])
    return ro, rings


def _ring_qubits_stimref(sw) -> list[list[int]]:
    """The data bits of Z̄13·Z_ref (the x_r bit) in the final MPP of stim_ref, in observable order (bit
    2ℓ + r)."""
    text = str(sw.circuit).splitlines()
    nring = sw.num_observables // 2
    mpp = [x for x in text if x.startswith("MPP ")][-1].split()[1:]
    if len(mpp) != 2 * nring:
        raise ValueError("the number of targets of the final stim_ref MPP is not 4ℓ")
    refs = set(sw.params["ref_coupling"]["refs"])
    out = []
    for prod in mpp[nring:]:
        terms = prod.split("*")
        if not all(t.startswith("Z") for t in terms):
            raise ValueError(f"the stim_ref x_r readout is not an all-Z product: {prod[:80]}")
        out.append([int(t[1:]) for t in terms if int(t[1:]) not in refs])
    return out


class Route2Bundle:
    """All circuit objects of one parameter group: stim_ref (the absolute frame, for the DEM and the sectors),
    the clifft true-T text, twin_gate (the L′ DEM), the magna text, and the detector <-> measurement-record
    mapping. Built once per worker process."""

    def __init__(self, P: dict):
        from checks.twin_gate import TwinGateError, twin_gate
        from routes.route2 import POSTSELECT_LAYERS, build_route2
        from to_magna import convert
        if int(P["min_layer"]) != POSTSELECT_LAYERS:
            raise ValueError(f"route 2 min_layer is fixed at {POSTSELECT_LAYERS}")
        kw = build_kwargs(P)
        self.kw = kw
        self.sw = build_route2(version="stim_ref", **kw)            # default _ref_frame="abs"
        cl = build_route2(version="clifft", **kw)
        if self.sw.params.get("ref_frame") != "abs" or self.sw.params.get("ref_coupling") is None:
            raise ValueError("stim_ref is not in the absolute frame")
        self.l = int(kw["l"])
        self.nring = 2 * self.l
        if self.sw.num_observables != 4 * self.l or cl.num_observables != self.nring:
            raise ValueError("observable count mismatch (stim_ref must be 4ℓ, clifft must be 2ℓ)")
        if cl.num_detectors != self.sw.num_detectors or not np.array_equal(cl.detector_layer, self.sw.detector_layer):
            raise ValueError("the detector layers of clifft and stim_ref disagree")
        self.layer = np.asarray(self.sw.detector_layer)
        self.nd = int(self.sw.num_detectors)
        self.acc_idx = np.flatnonzero(self.layer <= POSTSELECT_LAYERS)
        self.clifft = cl.circuit
        # the twin-column gate (raises TwinGateError on failure) and the L′ DEM
        tw_kw = {k: v for k, v in kw.items() if k != "coords"}
        tg = twin_gate(**tw_kw)
        self.dem_lprime = tg.pop("dem_lprime")
        self.twin = {k: tg[k] for k in ("num_detectors", "num_observables", "groups_orig", "groups_abs", "gc_twins",
                                        "silent_gc", "groups_lprime", "gc_twins_lprime", "twin_mass", "flips",
                                        "coupling_offsets")}
        # ambiguous groups still remaining after L′ (same detectors, different observables; for ℓ=5 catm3z with
        # p_init > 0 there is 1 group: the 2ℓ E(p_init) Z̄_r sharing the layer-2 check root) must all contain a
        # layer <= 3 detector (rejected by the hard postselection, they never appear alone in accepted shots);
        # same assertion as the Y version's Route2YBundle. Uses the worker's actual p_init.
        # Hard-required only for the formal check (catm3z); single (an ℓ=2 pipe development example, small code
        # distance; ℓ=2 r2 has 15 groups) only counts, without rejecting.
        from checks.twin_gate import lprime_groups_outside
        outside = lprime_groups_outside(self.dem_lprime, self.sw.detector_layer, POSTSELECT_LAYERS)
        if outside and P["check"] in ROUTE2_FORMAL_CHECKS:
            raise TwinGateError(f"L′ leaves {len(outside)} groups of 'same detectors, different observables' without "
                                f"a layer <= {POSTSELECT_LAYERS} detector: the frame of an accepted shot would be "
                                "ambiguous and cannot be decoded")
        self.twin["groups_lprime_outside_postselect"] = len(outside)
        # rings: the clifft readout order must match the x_r order of stim_ref (frame bit r <-> TPP_DAG row r)
        lines = cl.circuit.splitlines()
        self.ro, self.rings = _ring_qubits_clifft(lines, self.nring)
        if self.rings != _ring_qubits_stimref(self.sw):
            raise ValueError("the clifft readout rings do not match the ring order of the stim_ref frame bits")
        ins = [f"CONTROL[{CTRL_NAME}] " + " ".join(f"det[{i}]" for i in range(self.nd)) + " -> "
               + " ".join(f"ctrl[{j}]" for j in range(2 * self.nring))]
        for k, qs in enumerate(self.rings):
            ins += [f"CX ctrl[{2 * k}] {q}" for q in qs] + [f"CZ ctrl[{2 * k + 1}] {q}" for q in qs]
        self.magna_text = convert("\n".join(lines[:self.ro[0]] + ins + lines[self.ro[0]:]) + "\n",
                                  [int(i) for i in self.acc_idx])
        # detectors <-> measurement records (records in emission order; the final 2ℓ are the T-basis readout,
        # not sampled)
        det_recs, nrec = detector_records(cl.circuit)
        if len(det_recs) != self.nd:
            raise ValueError("the number of DETECTOR rows in the clifft text does not match the detector count")
        self.num_records = nrec
        self.num_sampled = nrec - self.nring
        mx = max((max(r) for r in det_recs if r), default=-1)
        if mx >= self.num_sampled:
            raise ValueError("a detector references one of the final T-basis readout records")
        from scipy import sparse
        rows = [i for i, r in enumerate(det_recs) for _ in r]
        cols = [c for r in det_recs for c in r]
        self.det_rec = sparse.csr_matrix((np.ones(len(rows), np.int32), (rows, cols)),
                                         shape=(self.nd, self.num_sampled))

    def info(self) -> dict:
        """The manifest circuit summary."""
        sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731
        c13 = str(self.sw.params["code13"])
        return {"code": c13.split("=", 1)[0], "code_full": c13, "code7": self.sw.params["code7"],
                "check": self.sw.params["check"], "num_detectors": self.nd,
                "num_observables": int(self.sw.num_observables), "num_rings": self.nring,
                "num_qubits": int(self.sw.num_qubits), "num_layers": int(self.layer.max()),
                "num_postselect_detectors": int(len(self.acc_idx)),
                "frame_bits": "bit r (r < 2l) = z_r (stim_ref obs r: Xbar13.Y_ref; flips when the residual contains Zbar); bit 2l + r = x_r"
                              "(obs 2l + r: Zbar13.Z_ref; flips when the residual contains Xbar); control bits ctrl[2r] = x_r (CX -> Xbar_r); ctrl[2r+1] = z_r (CZ -> Zbar_r)",
                "rings": self.rings, "observables": list(self.sw.observables),
                "ref_coupling": self.sw.params["ref_coupling"], "twin_gate": self.twin,
                "num_records": self.num_records, "num_sampled_records": self.num_sampled,
                "noise_model": self.sw.params.get("noise_model"),
                "sha256": sha(str(self.sw.circuit)), "clifft_sha256": sha(self.clifft),
                "magna_sha256": sha(self.magna_text), "dem_lprime_sha256": sha(str(self.dem_lprime))}


# =====================================================================================
# worker
# =====================================================================================
def relay_kwargs(P: dict) -> dict:
    """The route-2 Relay seven parameters = P["relay_kwargs"] (written into the manifest by run_formal at batch
    creation; a missing key raises KeyError rather than falling back to the constants in this file, so an old
    manifest is never silently given the new constants). gamma_dist_interval is restored to a tuple after the
    JSON round-trip."""
    kw = dict(P["relay_kwargs"])
    kw["gamma_dist_interval"] = tuple(float(x) for x in kw["gamma_dist_interval"])
    return kw


def compile_route2_task(circ, nring: int, num_sampled: int):
    """The magna text circuit -> the compiled task: the block-level error (the exact conditional probability
    that any ring's T-basis readout fails) + the per-ring moments.

    This performs the same lowering steps as the task {"error_observables": [0..2ℓ−1]} in
    magna.file_api.CompiledCircuit (_native.lower_record_success -> the physical circuit, output bits, the
    all-zeros target; task.outputs = the output bits), but additionally declares the observables [Z_{o_r}]
    (the [x, z] masks [0, 1 << r]), so that within the same sample r["moments"][r] = ⟨Π_acc Z_{o_r}⟩.
    Uses magna private interfaces (_native.lower_record_success, circuit_file._circuit_handle /
    _circuit_from_native); the version is pinned to EXPECTED_MAGNA_VERSION (the vendored wheel); switching magna
    versions requires rerunning tests/test_route2_ring_frame.py."""
    import magna
    from magna import _native
    from magna.circuit_file import _circuit_from_native, _circuit_handle
    phys, outputs, target = _native.lower_record_success(_circuit_handle(circ), tuple(range(nring)))
    if len(outputs) != nring or len(set(outputs)) != nring:
        raise ValueError(f"magna's record-success lowering produced {len(outputs)} output bits (expected 2ℓ = {nring})")
    pc = _circuit_from_native(phys, circ.controllers)
    tc = _circuit_from_native(target, circ.controllers)
    if pc.num_records < num_sampled:           # the lowering may drop the final readout records (ℓ=5 catm3z) or keep them (ℓ=2 single)
        raise ValueError(f"the lowered record count {pc.num_records} < the sampled record count {num_sampled}")
    task = {"schema_version": 1, "outputs": list(outputs), "observables": [[0, 1 << r] for r in range(nring)],
            "sample_records": list(range(num_sampled))}           # excludes the final readouts => error = the exact conditional failure probability
    return magna.compile_circuit(pc, task=task, options=dict(MAGNA_OPTIONS), ideal_state=tc)


def ring_fail_probs(acceptance: float, moments, nring: int) -> np.ndarray:
    """One shot's magna (acceptance, moments) -> the per-ring exact conditional failure probabilities
    (a − m_r)/2 (a rejected shot has a = 0 and m_r = 0 -> 0)."""
    m = np.asarray([float(v) for v in moments], dtype=np.float64)
    if m.shape != (nring,):
        raise Route2AlignmentError(f"magna returned {m.shape} moments, expected 2ℓ = {nring}")
    return (float(acceptance) - m) / 2.0


class _State:
    """The controller callback log (in call order; cleared for every chunk)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.dets: list[np.ndarray] = []
        self.rows: list[dict | None] = []
        self.error: BaseException | None = None


class Route2Worker:
    """One per process: the circuit, the decoder, the compiled magna task, and the callback."""

    def __init__(self, P: dict, bundle: Route2Bundle | None = None):
        require_magna()
        import magna
        from soft_output_decoder import SoftOutputDecoder
        self.P = P
        self.b = bundle or Route2Bundle(P)
        b = self.b
        self.dec = SoftOutputDecoder(b.sw, seed=int(P["relay_seed"]), relay_backend="fast",
                                     relay_kwargs=relay_kwargs(P), aug_iter_penalty_c=float(P["aug_iter_penalty_c"]),
                                     row_cache_size=int(P["row_cache_size"]), dem=b.dem_lprime,
                                     sector_det_mask=b.layer > ROUTE2_MIN_LAYER)
        self.st = _State()
        self.zero = (0,) * (2 * b.nring)
        reg = magna.ControllerRegistry()
        reg.register(CTRL_NAME, self._callback, version="route2-relay-lprime")
        circ = magna.parse_circuit(b.magna_text, controllers=reg)
        if circ.num_records != b.num_records:
            raise ValueError(f"magna's record count {circ.num_records} != the text-parsed {b.num_records}")
        self.comp = compile_route2_task(circ, b.nring, b.num_sampled)

    # ---- controller: magna's main thread, called exactly once per shot ----
    def _callback(self, bits, config):
        st = self.st
        try:
            det = np.fromiter(bits, dtype=np.uint8, count=self.b.nd)
            st.dets.append(det)
            if det[self.b.acc_idx].any():
                st.rows.append(None)
                return self.zero
            dec = self.dec
            r0, c0 = dec.relay.stats["decode_cpu_s"], time.process_time()
            out = dec.decode(det[None, :])
            c1, r1 = time.process_time(), dec.relay.stats["decode_cpu_s"]
            pred = out["predicted"][0]
            nr = self.b.nring
            z, x = pred[:nr], pred[nr:]
            row = {k: out[k][0] for k in ("g_eff", "gap", "g_eff_aug", "gap_aug", "q_balanced", "converged",
                                          "iterations", "decode_ok")}
            row["frame"] = pred.copy()
            row["relay_cpu_s"] = r1 - r0
            row["soft_cpu_s"] = max(0.0, (c1 - c0) - (r1 - r0))
            st.rows.append(row)
            return tuple(int(v) for k in range(nr) for v in (x[k], z[k]))
        except BaseException as e:               # noqa: BLE001 (an exception must not cross the native callback; recorded and re-raised after sample returns)
            if st.error is None:
                st.error = e
            st.rows.append(None)
            return self.zero

    def run_chunk(self, i: int, n: int) -> tuple[dict, dict]:
        """Chunk i (n shots) -> (chunk arrays, timing summary)."""
        from acceptance_curve import first_detection_layer
        from run.settle import pack_mask
        b, st, dec = self.b, self.st, self.dec
        st.reset()
        rng = random.Random(int(self.P["seed"]) + i)
        acc = np.zeros(n, bool)
        fail = np.zeros(n, np.float64)
        rings = np.zeros((n, b.nring), np.float64)
        weight = np.zeros(n, np.float64)
        dets = np.zeros((n, b.nd), np.uint8)
        t0, c0 = time.time(), time.process_time()
        for s in range(n):
            n0 = len(st.dets)
            r = self.comp.sample(rng)
            if st.error is not None:
                raise st.error
            if len(st.dets) != n0 + 1 or int(r["decoder_calls"]) != 1:
                raise Route2AlignmentError(f"chunk {i} shot {s}: the controller was called {len(st.dets) - n0} times "
                                           f"and decoder_calls={r['decoder_calls']} (both must be 1)")
            d = st.dets[-1]
            rec = np.asarray(r["sampled_records"], dtype=np.int32)
            if rec.shape != (b.num_sampled,):
                raise Route2AlignmentError(f"chunk {i} shot {s}: sampled_records length {rec.shape} != {b.num_sampled}")
            if not np.array_equal((b.det_rec @ rec) & 1, d):
                raise Route2AlignmentError(f"chunk {i} shot {s}: the detectors recomputed from sampled_records do not match the callback input")
            a = float(r["acceptance"])
            mine = not d[b.acc_idx].any()
            if a not in (0.0, 1.0) or bool(a) != mine:
                raise Route2AlignmentError(f"chunk {i} shot {s}: magna acceptance {a} != the callback verdict {mine}")
            if (st.rows[-1] is not None) != mine:
                raise Route2AlignmentError(f"chunk {i} shot {s}: the decode log does not match the acceptance bit")
            e = float(r["error"])
            if not mine and e != 0.0:
                raise Route2AlignmentError(f"chunk {i} shot {s}: a rejected shot has error = {e}")
            fr = ring_fail_probs(a, r["moments"], b.nring)
            if not mine and np.any(fr != 0.0):
                raise Route2AlignmentError(f"chunk {i} shot {s}: a rejected shot has nonzero per-ring failure probabilities")
            tol = 1e-12
            if np.any(fr < -tol) or np.any(fr > 1 + tol) or e < fr.max() - tol or e > fr.sum() + tol:
                raise Route2AlignmentError(f"chunk {i} shot {s}: the per-ring failure probabilities {fr.tolist()} are "
                                           f"incompatible with the block-level error {e} "
                                           "(0 <= f_r <= 1 and max_r f_r <= error <= Σ_r f_r required)")
            m_, x_ = r["weight_scientific"]
            acc[s], fail[s], weight[s] = mine, e, float(m_) * 2.0 ** int(x_)
            rings[s] = np.clip(fr, 0.0, 1.0)
            dets[s] = d
        wall, cpu = time.time() - t0, time.process_time() - c0
        k = 4 * b.l
        arr = {"first_layer": first_detection_layer(dets, b.layer), "accepted": acc, "decoded": acc.copy(),
               "fail_prob": fail, "fail_prob_rings": rings, "weight": weight}
        frame = np.zeros((n, k), np.uint8)
        fields = (("g_eff", np.float32, np.nan), ("gap", np.float32, np.nan), ("g_eff_aug", np.float32, np.nan),
                  ("gap_aug", np.float32, np.nan), ("q_balanced", np.float32, np.nan), ("converged", bool, False),
                  ("iterations", np.int32, -1), ("decode_ok", bool, False), ("relay_cpu_s", np.float32, np.nan),
                  ("soft_cpu_s", np.float32, np.nan))
        for key, dtype, fill in fields:
            arr[key] = np.full(n, fill, dtype=dtype)
        for s, row in enumerate(st.rows):
            if row is None:
                continue
            frame[s] = row["frame"]
            for key, _, _ in fields:
                arr[key][s] = row[key]
        arr["frame"] = pack_mask(frame)
        arr["acc_dets_packed"] = np.packbits(dets[acc], axis=1, bitorder="little")
        assert set(arr) == set(CHUNK_FIELDS)
        dec_cpu = float(np.nansum(arr["relay_cpu_s"]) + np.nansum(arr["soft_cpu_s"]))
        info = {"n": n, "accepted": int(acc.sum()), "decoded": int(acc.sum()), "wall_s": wall, "cpu_s": cpu,
                "relay_cpu_s": float(np.nansum(arr["relay_cpu_s"])), "soft_cpu_s": float(np.nansum(arr["soft_cpu_s"])),
                "magna_cpu_s": max(0.0, cpu - dec_cpu)}
        return arr, info
