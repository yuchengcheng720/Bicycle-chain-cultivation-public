"""Route 1 (megaquop): 2ℓ same-orientation Steane T̄ blocks → directly measure all BC(ℓ,7) stabilizers,
R noisy rounds + one noiseless final round (defaults ℓ=3, R=3).

The 7 qubits of block k are exactly BC(ℓ,7)'s ring d = rings()[k]; no Bell pairs, no extra data qubits; the
ring logicals X̄_d/Z̄_d commute with all BC checks — the same operator before and after the switch, no frame
fix.

Input boundary (noise and scheduling conventions in the README): the DEPOLARIZE1 wait step after the input
is kept and the round-1 ancilla reset happens in the same step, so the input data idle exactly once before
the first CX layer. Each round is a reset step + 8 CX layers + a measurement step (the data idle twice per
round); the final round is a noiseless MPP.

Qubit assignment: data 0..n-1; X ancillas n..n+ℓm-1; Z ancillas n+ℓm..n+2ℓm-1; the stim version's reference
qubits n+2ℓm..n+2ℓm+2ℓ-1 (noiseless). Detector layers: layer 1 = the first-layer anchor (the switching
round), layer r = round r's difference, layer R+1 = the terminal difference; coordinates (layer, basis,
index)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.boundaries import VERSIONS, final_mpp, input_blocks, readout_observables  # noqa: E402
from core.codes import BCCode  # noqa: E402
from core.detectors import anchor_basis, emit_anchor, emit_diff  # noqa: E402
from core.rounds import SyndromeLayout, syndrome_round  # noqa: E402
from core.timeline import SwitchCircuit, Timeline  # noqa: E402

# The single interface quantity of stage 1: the per-block logical error rate of the magic state (kept_err;
# unitary injection, exact T, p=1e-3, uniform noise, full postselection). Defined only here (route 2 imports
# it from this module). Value = the stage-1 formal batch (zflag check + rule-5 rescheduling, rules-1-6 direct
# noising):
#   data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019/
#   3.356e-7 (kept_err 3.3564893837757995e-07, Wilson95 [3.221, 3.498]e-7, 2266 logical errors, keep 0.6751).
P_INIT_STEANE_CULTIVATION = 3.356e-7
# A further stage-1 value, 8.88e-7 (Wilson95 [8.54, 9.24]e-7), from a 4e9-shot stage-1 batch with the double
# check and the gen schedule (not shipped). No formal batch uses it; some circuit-hash tests build their
# circuits with it, and it must be passed explicitly as p_init.
P_INIT_STEANE_CULTIVATION_LEGACY = 8.88e-7

# The stage-1 output error rate of the |Y⟩ variant, written the same way as for T:
#   data/stage1/Y/unitary-Y-double-compact-shots10000000000-formal-seed20261024/
#   1.409e-7 (kept_err 1.4093028066684875e-07, Wilson95 [1.326, 1.498]e-7, 1022 logical errors, keep 0.7251813).
#   The default p_init of route-1 Y and route-2 Y.
P_INIT_Y = 1.409e-7
# P_INIT_Y_STATUS is written into the run manifest; it matches the p_init_status of the shipped
# data/route1/Y/ records and names the stage-1 batch above.
P_INIT_Y_STATUS = ("measured: data/stage1/Y/"
                   "unitary-Y-double-compact-shots10000000000-formal-seed20261024/ (kept_err 1.4093e-7; Wilson95 1.326-1.498e-7; 1022 errors; keep 0.7251813)")

# Relay seven-parameter set: the route-1 (BC(3,7)) parameters of paper Table V, shared by both targets (T and
# Y). run_formal records it in the manifest's params.relay_kwargs; the workers take
# it from params.
RELAY_KWARGS_ROUTE1 = {"alpha": 1.15, "gamma0": 0.2, "gamma_dist_interval": (-0.24, 0.54),
                       "num_sets": 500, "pre_iter": 40, "set_max_iter": 80, "stop_nconv": 5}
# Runtime manifest data; the shipped route-1 records (data/route1/*/manifest.json) carry the same string.
RELAY_PARAMS_STATUS_ROUTE1 = 'final: route-1 BC(3,7) production parameters (paper Table V)'

#: target magic state (the settlement failure weights change with it; the route-1 circuit is the same for both states
#: except the p_init value, whose default depends on the state; the stage-1 batches behind the two p_init values
#: differ in the check: zflag for |T>, double for |Y>)
STATES = ("T", "Y")


def p_init_default(state: str = "T", noise: str = "uniform") -> float:
    """Per-state p_init defaults (uniform): T = P_INIT_STEANE_CULTIVATION (3.356e-7), Y = P_INIT_Y
    (1.409e-7)."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    if noise != "uniform":
        raise ValueError("noise must be 'uniform'")
    return P_INIT_STEANE_CULTIVATION if state == "T" else P_INIT_Y

# Default hard-postselection window W: postselect_mask = detector_layer <= W; only the switching round is
# hard-postselected.
DEFAULT_POSTSELECT_LAYERS = 1

M_BC = 7   # same-orientation Steane blocks fill the length-7 rings


def build_route1(p: float = 1e-3, p_init: float = P_INIT_STEANE_CULTIVATION, l: int = 3, rounds: int = 3,
                 version: str = "stim", postselect_layers: int = DEFAULT_POSTSELECT_LAYERS,
                 coords: bool = True, noise: str = "uniform") -> SwitchCircuit:
    """The switching circuit (current conventions): 2ℓ Steane T̄ blocks → BC(ℓ,7).

    Parameters:
      p        uniform depolarizing strength.
      p_init   E(p_init) Z̄ per block (the stage-1 kept_err); pass 0 for distance checks.
      l        ℓ of BC(ℓ,7) (default 3; ℓ=5 is the same code as route 2's first segment).
      rounds   number of noisy full-stabilizer rounds R, followed by one extra noiseless final round.
      version  "stim" (reference-qubit Bell boundary, 2·2ℓ observables) or "clifft" (true T states, 2ℓ
               observables, returns the text).
      postselect_layers  W: postselect_mask = detector_layer <= W (default 1 = hard-postselect only the
               switching round).
      coords   whether DETECTOR carries (layer, basis, index) coordinates (False only for text comparison).
      noise    noise model; only "uniform" (default) is accepted (anything else raises ValueError).
    Returns an object field-compatible with the production SwitchCircuit.
    """
    if version not in VERSIONS:
        raise ValueError("version must be 'stim' or 'clifft'")
    if rounds < 1:
        raise ValueError("rounds >= 1")
    if postselect_layers < 0:
        raise ValueError("postselect_layers >= 0")
    code = BCCode(l, M_BC)
    n, nchk = code.n, code.nchk
    lay = SyndromeLayout(code, data=list(range(n)), xanc=[n + c for c in range(nchk)],
                         zanc=[n + nchk + c for c in range(nchk)])
    nblk = len(code.rings())
    refs = [n + 2 * nchk + k for k in range(nblk)] if version == "stim" else []
    tl = Timeline(p, quiet=refs, coords=coords, noise=noise)

    input_blocks(tl, lay, version, refs, p_init)
    D1 = anchor_basis(code.H, code.steane_stabilizer_vectors())   # X and Z identical (self-dual CSS, same-support Steane)

    prev = None
    for r in range(1, rounds + 1):
        recs = syndrome_round(tl, lay)     # r = 1: the reset step is itself the post-input DEP1 wait step (data idle once)
        for typ in ("X", "Z"):
            if r == 1:
                emit_anchor(tl, D1, recs[typ], 1, typ)
            else:
                emit_diff(tl, recs[typ], prev[typ], r, typ)
        prev = recs
    for typ in ("X", "Z"):
        emit_diff(tl, final_mpp(tl, lay, typ), prev[typ], rounds + 1, typ)
    readout_observables(tl, lay, version, refs)

    text = tl.text()
    layer, basis = tl.detector_layer, tl.detector_basis
    nq = n + 2 * nchk + len(refs)
    if version == "stim":
        import stim
        circ = stim.Circuit(text)
        assert circ.num_detectors == len(layer) and circ.num_observables == len(tl.obs_desc)
        assert circ.num_qubits == nq
    else:
        circ = text
    return SwitchCircuit(circuit=circ, version=version,
                         postselect_mask=layer <= postselect_layers,
                         detector_layer=layer, detector_basis=basis, observables=list(tl.obs_desc),
                         num_detectors=len(layer), num_observables=len(tl.obs_desc), num_qubits=nq,
                         num_measurements=tl.num_measurements,
                         params=dict(route=1, code=f"{code.name}=[[{n},{code.k}]]", l=l, m=M_BC, n_blocks=nblk,
                                     p=p, p_init=p_init, rounds=rounds, noise=noise,
                                     schedule="interleaved depth-8 (SCHED_X/SCHED_Z)",
                                     noise_model="switching 2026-10-18 (input wait step merged with round-1 reset)",
                                     postselect_layers=postselect_layers, num_layers=rounds + 1,
                                     num_steps=tl.num_steps))


def ring_failure_weight(ox: np.ndarray, oz: np.ndarray, state: str = "T") -> np.ndarray:
    """Per-ring failure weights (ox = X̄X_R bits flipped, oz = Z̄Z_R bits flipped; residual Z̄ ⇔ (1,0),
    X̄ ⇔ (0,1), Ȳ ⇔ (1,1)). T: Z̄ → 1, X̄/Ȳ → ½ (|⟨T|P|T⟩|²); Y: X̄ → 1, Z̄ → 1, Ȳ → 0, i.e.
    w = ox ⊕ oz (1 − F against |Y⟩)."""
    ox, oz = np.asarray(ox, bool), np.asarray(oz, bool)
    if state == "T":
        return np.where(ox & ~oz, 1.0, np.where(oz, 0.5, 0.0))
    if state == "Y":
        return (ox ^ oz).astype(np.float64)
    raise ValueError(f"state must be one of {STATES}")


def stim_weighted_failure(obs: np.ndarray, state: str = "T") -> tuple[np.ndarray, np.ndarray]:
    """stim-version observables (shots × 2·nblk) → (per-block expected failure weight w_d, probability of any
    block failing, 1 − prod(1 − w_d)). state="T" (default): only an X̄X_R flip ⇒ Z̄ residual ⇒ 1; a Z̄Z_R flip
    (regardless of X̄X_R) ⇒ X̄/Ȳ residual ⇒ 1/2. state="Y": w_d = X̄X_R ⊕ Z̄Z_R (X̄, Z̄ residuals ⇒ 1,
    Ȳ ⇒ 0)."""
    nblk = obs.shape[1] // 2
    ox = obs[:, :nblk].astype(bool)
    oz = obs[:, nblk:2 * nblk].astype(bool)
    w = ring_failure_weight(ox, oz, state)
    return w, 1.0 - np.prod(1.0 - w, axis=1)
