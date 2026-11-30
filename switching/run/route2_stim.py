# -*- coding: utf-8 -*-
"""Worker for route-2 |Y⟩ formal batches: stim sampling + offline Relay decoding + forced-gap soft filtering,
persisted per shot.

Differences from the T worker (run/route2_magna.py):
  · The circuit is build_route2(target="Y", check="H3p2", version="stim_ref") (core/double_check_y.py; fully
    Clifford, so stim is exact); no clifft/magna and no magna wheel are needed; sampling uses the stim detector
    sampler (chunk i's seed = seed + i, as route 1).
  · Failure is 0/1 counting: per ring w_r = (z_r ⊕ ẑ_r) ⊕ (x_r ⊕ x̂_r) (stim_ref absolute frame: obs r = z_r =
    X̄13·Y_ref, obs 2ℓ + r = x_r = Z̄13·Z_ref; X̄/Z̄ residuals -> 1, the Ȳ residual is trivial for |Y⟩ -> 0).
    There are no exact conditional probabilities from magna; settlement sweeps tau by counting with Wilson
    intervals (the same route-1 path of run/settle.py, state="Y").
  · No twin-column gate (checks/twin_gate.py): in the H3p2 stim_ref full DEM, every "same detectors, different
    observables" group contains a layer <= 3 detector. The circuit-fault groups (12 each for r2 and r7 when
    p_init = 0) differ only by x_r and z_r flipping together, leaving x_r ⊕ z_r unchanged; for p_init > 0 there
    are 2 further groups where x ⊕ z differs: the input E(p_init) Z̄_r is caught by the check-root detectors
    (the whole tree A1 plus the half tree H0 / H1 containing it), and the Z̄_r detectors of the 5 rings of the
    same half are identical while z_r differs - these sit at hard-postselection layer 2 and cannot appear alone
    in an accepted shot (they can only cancel the layer <= 3 bits pairwise with other columns, at O(p·p_init)
    and above). The Bundle verifies every group at construction: if any group with differing x ⊕ z lacks a
    layer <= 3 detector, ValueError; groups entirely inside the hard-postselection layers are recorded in
    manifest circuit.twin. Whichever side Relay picks for a circuit twin does not change the Y failure bits;
    decoding uses the original DEM, with no L′ relabeling.
  · The soft filter is as in the T worker: SoftOutputDecoder(dem=original DEM, sector_det_mask=layer > 3); the
    sector subproblems are built on the layer >= 4 sub-DEM (accepted shots have layers <= 3 all zero). For H3p2
    r7 the two sector sub-DEMs have 5590 columns each, with no ambiguous groups and no dangling columns (r2:
    1040 each); the full-DEM sector projection has 14 / 8 ambiguous groups (twins), so the soft filter cannot
    use the full-DEM projection.
Flow: any layer <= 3 detector triggers -> discard (accepted = decoded = False, all soft values NaN); otherwise
  Relay (fast backend, run-level seed = --seed, seeded per syndrome; the seven parameters = manifest
  params.relay_kwargs, new batches take the final route2_magna.RELAY_KWARGS_ROUTE2, shared with the T worker;
  the iteration penalty c = 2.4, as route 1) produces the 4ℓ-bit frame on the full DEM, and the same decode
  call yields the soft quantities. The accepted shots of a chunk are decoded in one batch call (the whole-row
  cache deduplicates by syndrome).
Chunk fields (as route 1's run_formal.decode_chunk, plus the two Y failure fields): first_layer(uint8),
  decoded(bool), raw_obs / resid (uint64 masks, bit j = stim_ref obs j), fail_rings (uint16, bit r = w_r),
  fail (any ring w_r), g_eff, gap, g_eff_aug, gap_aug, q_balanced(float32), converged, iterations(int32),
  decode_ok.
The Relay seven parameters and c are as the T worker (the final values, see the route2_magna header).
p_init defaults to routes.route1.P_INIT_Y = 1.409e-7 (measured by the stage-1 Y formal batch).
Depends only on in-repo modules; does not import magna.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_ROOT = HERE.parent                                   # switching/
CODE_ROOT = MODULE_ROOT.parent                              # repository root
for _p in (MODULE_ROOT, CODE_ROOT / "decoder_soft_output_filter"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: hard-postselection layer (= routes.route2_y.POSTSELECT_LAYERS_Y)
ROUTE2_Y_MIN_LAYER = 3
#: checks supported for the Y target (= core.double_check_y.Y_CHECKS)
ROUTE2_Y_CHECKS = ("H3p2",)
CHUNK_FIELDS_Y = ("first_layer", "decoded", "raw_obs", "resid", "fail_rings", "fail", "g_eff", "gap", "g_eff_aug",
                  "gap_aug", "q_balanced", "converged", "iterations", "decode_ok")


def y_ring_failures(resid: np.ndarray) -> np.ndarray:
    """(n, 4ℓ) residual bits (stim_ref frame order: the first 2ℓ bits z_r, the last 2ℓ bits x_r) -> (n, 2ℓ)
    per-ring Y failure bits w_r = z_r ⊕ x_r."""
    r = np.asarray(resid, np.uint8)
    nr = r.shape[1] // 2
    return r[:, :nr] ^ r[:, nr:2 * nr]


class Route2YBundle:
    """The circuit objects of one parameter group for route 2 Y: the stim_ref circuit, the full DEM, layers,
    and the twin-group verification. Built once per worker process."""

    def __init__(self, P: dict):
        import re

        from checks.distance import signatures
        from checks.twin_gate import ambiguous_groups, obs_groups
        from routes.route2 import build_route2
        if int(P["min_layer"]) != ROUTE2_Y_MIN_LAYER:
            raise ValueError(f"route 2 min_layer is fixed at {ROUTE2_Y_MIN_LAYER}")
        if P["check"] not in ROUTE2_Y_CHECKS:
            raise ValueError(f"route 2 Y check must be one of {ROUTE2_Y_CHECKS}")
        self.sw = build_route2(target="Y", check=P["check"], version="stim_ref", p=float(P["p"]),
                               p_init=float(P["p_init"]), l=int(P["l"]), rounds13=int(P["rounds"]), coords=False,
                               noise=P.get("noise", "uniform"))
        sw = self.sw
        self.l = int(P["l"])
        self.nring = 2 * self.l
        if sw.num_observables != 4 * self.l:
            raise ValueError("the stim_ref observable count must be 4ℓ")
        obs = list(sw.observables)
        if not (all("Xbar13*Y_ref" in d for d in obs[:self.nring]) and all("Zbar13*Z_ref" in d for d in obs[self.nring:])):
            raise ValueError("the stim_ref observable layout is not [z_r (Xbar13*Y_ref) x 2ℓ, x_r (Zbar13*Z_ref) x 2ℓ]")
        self.layer = np.asarray(sw.detector_layer)
        self.nd = int(sw.num_detectors)
        self.dem = sw.circuit.detector_error_model(decompose_errors=False)
        sig = signatures(self.dem)
        og = obs_groups(sig)
        groups = ambiguous_groups(sig)
        lo = (1 << self.nring) - 1
        xz = lambda o: (o & lo) ^ (o >> self.nring)  # noqa: E731
        ps = 0
        for i in np.nonzero(self.layer <= ROUTE2_Y_MIN_LAYER)[0]:
            ps |= 1 << int(i)
        differ = [d for d in groups if len({xz(o) for o in og[d]}) > 1]
        bad = [d for d in differ if not d & ps]
        if bad:
            raise ValueError(f"the full DEM has {len(bad)} groups of 'same detectors, differing x⊕z' without a "
                             f"layer <= {ROUTE2_Y_MIN_LAYER} detector: the Y failure bits of accepted shots would be "
                             "ambiguous, so decoding without relabeling is impossible")
        self.twin = {"ambiguous_groups": len(groups), "ambiguous_groups_xor_differs": len(differ),
                     "ambiguous_groups_xor_differs_outside_postselect": 0,
                     "note": "ambiguous groups with equal x xor z differ only by flipping x_r and z_r together; trivial for the Y criterion; groups with different x xor z (input E(p_init) Zbar_r; "
                             "five rings on the same half-tree share the check root detector) all lie in hard-postselection layer <=3 and do not appear separately in accepted shots; L-prime is not used"}
        labels = []
        for d in obs[:self.nring]:
            m = re.match(r"\s*ring\((\d+),\s*(\d+)\)", d)
            labels.append(f"beta{m.group(1)}_i{m.group(2)}" if m else d.split(":", 1)[0])
        self.ring_labels = labels

    def info(self) -> dict:
        """The manifest circuit summary (including ring_pairs / ring_labels used by settle: ring r = (obs r =
        z_r, obs 2ℓ + r = x_r))."""
        sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731
        sw = self.sw
        c13 = str(sw.params["code13"])
        return {"code": c13.split("=", 1)[0], "code_full": c13, "code7": sw.params["code7"], "target": "Y",
                "check": sw.params["check"], "version": "stim_ref", "num_detectors": self.nd,
                "num_observables": int(sw.num_observables), "num_rings": self.nring, "num_qubits": int(sw.num_qubits),
                "num_layers": int(self.layer.max()),
                "num_postselect_detectors": int((self.layer <= ROUTE2_Y_MIN_LAYER).sum()),
                "ring_pairs": [[r, r + self.nring] for r in range(self.nring)], "ring_labels": self.ring_labels,
                "frame_bits": "bit r (r < 2l) = z_r (obs r: Xbar13.Y_ref; flips when the residual contains Zbar); bit 2l + r = x_r (Zbar13.Z_ref; flips when the residual contains Xbar); "
                              "Y failure w_r = z_r xor x_r",
                "observables": list(sw.observables), "ref_coupling": sw.params["ref_coupling"],
                "twin": self.twin, "noise_model": sw.params.get("noise_model"),
                "sha256": sha(str(sw.circuit)), "dem_sha256": sha(str(self.dem))}


class Route2YWorker:
    """One per process: the circuit and the decoder. The decoder (with its whole-row and sector caches) is
    reused across chunks."""

    def __init__(self, P: dict, bundle: Route2YBundle | None = None):
        from soft_output_decoder import SoftOutputDecoder

        from run.route2_magna import relay_kwargs
        self.P = P
        self.b = bundle or Route2YBundle(P)
        b = self.b
        self.dec = SoftOutputDecoder(b.sw, seed=int(P["relay_seed"]), relay_backend="fast",
                                     relay_kwargs=relay_kwargs(P), aug_iter_penalty_c=float(P["aug_iter_penalty_c"]),
                                     row_cache_size=int(P["row_cache_size"]), dem=b.dem,
                                     sector_det_mask=b.layer > ROUTE2_Y_MIN_LAYER)
        self.sampler = None

    def run_chunk(self, i: int, n: int) -> tuple[dict, dict]:
        """Chunk i (n shots, stim seed = seed + i) -> (chunk arrays, timing summary)."""
        from acceptance_curve import first_detection_layer

        from run.settle import pack_mask
        b, dec = self.b, self.dec
        t0, c0 = time.time(), time.process_time()
        sampler = b.sw.circuit.compile_detector_sampler(seed=int(self.P["seed"]) + i)
        dets, obs = sampler.sample(n, separate_observables=True)
        c_samp = time.process_time()
        first = first_detection_layer(dets, b.layer)
        todo = first > ROUTE2_Y_MIN_LAYER
        r0 = dec.relay.stats["decode_cpu_s"]
        r = dec.decode(dets[todo])
        relay_cpu = dec.relay.stats["decode_cpu_s"] - r0
        k = obs.shape[1]
        pred = np.zeros((n, k), np.uint8)
        pred[todo] = r["predicted"]
        resid = obs.astype(np.uint8) ^ pred
        w = y_ring_failures(resid)
        w[~todo] = 0
        arr = {"first_layer": first, "decoded": todo, "raw_obs": pack_mask(obs.astype(np.uint8)),
               "resid": pack_mask(resid), "fail_rings": pack_mask(w).astype(np.uint16), "fail": w.any(axis=1)}
        for key, dtype, fill in (("g_eff", np.float32, np.nan), ("gap", np.float32, np.nan),
                                 ("g_eff_aug", np.float32, np.nan), ("gap_aug", np.float32, np.nan),
                                 ("q_balanced", np.float32, np.nan), ("converged", bool, False),
                                 ("iterations", np.int32, -1), ("decode_ok", bool, False)):
            a = np.full(n, fill, dtype=dtype)
            a[todo] = r[key]
            arr[key] = a
        assert set(arr) == set(CHUNK_FIELDS_Y)
        cpu = time.process_time() - c0
        info = {"n": n, "accepted": int(todo.sum()), "decoded": int(todo.sum()), "unique": int(r["num_unique"]),
                "wall_s": time.time() - t0, "cpu_s": cpu, "sample_cpu_s": c_samp - c0, "relay_cpu_s": float(relay_cpu),
                "soft_cpu_s": max(0.0, cpu - (c_samp - c0) - float(relay_cpu))}
        return arr, info
