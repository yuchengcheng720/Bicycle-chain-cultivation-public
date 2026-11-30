"""Space-time volume V_T of the gigaquop route (App. E.3 "Volume of the gigaquop route",
the gigaquop block of Table IV, "our volume" entries).

Convention (App. E.3):
  * a round ends with a measurement; the CATM3_Z double check on BC(5,7) reads its cat
    states out once -> one round; the noiseless final MPP / readout is not a round; the 10
    noiseless reference qubits of the circuit are not counted;
  * N_q of a round = qubits live at any step of the round; Stage-1 slots waiting for each
    other are not charged;
  * qubit*layers: gates, resets and Z measurements one layer, an X-basis reset or
    measurement two, except inside a CX step (bc7:cx4, bc13r1:cx5), which stays one layer;
    a shot rejected by a hard detector stops paying at the step that completes the detector.
Rounds (steps of switching/routes/route2.py::_build_catm3z): BC(5,7) switch 0-9 | double
check 10-13 | BC(5,13) round 1 (switch) 14-23 | rounds 2-7, ten steps each. Hard
postselection = detector layers <= 3.
phi(rho): first hard detector to fire, sampled on the S-surrogate circuit (version="stim");
its hard-postselection retention is compared with the measured kappa_h = 2785914089/5e10 of
the 5e10 campaign (data/route2/stats/campaign_totals.json); rounds 4-9 use the measured
kappa_h.

Pinned inputs (from the shipped data; see also figures/gen_route1_cost.py):
  ETA      = 0.6751101347  stage-1 retention (data/stage1/...seed20261019 summary.json keep_rate_raw)
  V1       = (13 + 14 + 15*(0.84840 + 0.81136))/ETA  stage-1 qubit*rounds per kept Steane state
             (live-qubit rounds 13/14/15/15, double-check arrivals s_25 = 0.84840, s_33 = 0.81136)
  L1       = 594.3/ETA     stage-1 qubit*layers per kept Steane state (880.3)
  KAPPA_H  = 2785914089/5e10   measured hard-postselection retention (route-2 5e10 campaign)
  KAPPA_OP = 2709281626/5e10   operating point (gen_route2_cost.py, K = 10, end of sweep)

Usage: python figures/route2_volume.py [shots=4000000] [seed=20261119]
Expected (4e6 shots, seed 20261119): phi = 1, 0.48736, 0.42591; kappa_h(sim) 0.055743;
Vbar2 = 560.67; V_T = 2453.4 at kappa = 0.054186; 101 layers after Stage 1, qubit*layers
per shot 4554.4, V_T,L = 24651.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "switching"))
from core import timeline as T                    # noqa: E402

ETA = 0.6751101347                    # Stage-1 retention (Sec. III A)
V1 = (13 + 14 + 15 * (0.84840 + 0.81136)) / ETA     # App. E.3, qubit*rounds per kept Steane state (76.871; live
                                                     # qubits per round 13/14/15/15 as in Chen's volume_calc.py)
L1 = 594.3 / ETA                      # App. E.3, qubit*layers per kept Steane state (880.3)
KAPPA_H = 2785914089 / 5e10           # measured hard-postselection retention (route-2 5e10 campaign)
KAPPA_OP = 2709281626 / 5e10         # operating point, gen_route2_cost.py (K = 10, end of sweep)
TWO_L = 10

REC = {"steps": [], "dets": []}
_commit, _step, _det = T.Timeline.commit, T.Timeline.step, T.Timeline.detector


def _rec_step(self):
    self._m_at_open = self.num_measurements
    return _step(self)


def _rec_commit(self, s):
    live0 = set(self.live) - self.quiet
    resets, meas, gates = set(), set(), set()
    rq = []
    for o in s._ops:
        if o.name in T._RESETS:
            resets.add(o.name); rq += list(o.qubits)
        elif o.name in T._MEASURES:
            meas.add(o.name)
        else:
            gates.add(o.name)
    _commit(self, s)
    REC["steps"].append(dict(live=live0 | set(rq), resets=resets, meas=meas, gates=gates,
                             mrange=(self._m_at_open, self.num_measurements)))


def _rec_det(self, recs, layer, basis, index):
    REC["dets"].append(list(recs))
    return _det(self, recs, layer, basis, index)


T.Timeline.step, T.Timeline.commit, T.Timeline.detector = _rec_step, _rec_commit, _rec_det
from routes.route2 import build_route2              # noqa: E402


def structure():
    sc = build_route2(version="stim")
    steps = REC["steps"]
    m2s = {m: k for k, st in enumerate(steps) for m in range(*st["mrange"])}
    dstep = np.array([max(m2s.get(m, 10**6) for m in r) for r in REC["dets"]])
    return sc, steps, dstep


def main():
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261119
    c0 = build_route2(p=0.0, p_init=0.0, version="stim").circuit
    assert not c0.compile_detector_sampler(seed=1).sample(2000).any(), "noiseless detectors not deterministic"
    REC["steps"].clear(); REC["dets"].clear()
    sc, steps, dstep = structure()
    ns = len(steps)
    assert ns == 84, ns
    ps = np.nonzero(np.asarray(sc.postselect_mask))[0]
    sps = dstep[ps]
    first = defaultdict(int)
    smp = sc.circuit.compile_detector_sampler(seed=seed)
    kept = 0
    for b in range(0, shots, 50_000):
        n = min(50_000, shots - b)
        d = smp.sample(n)[:, ps]
        f = np.full(n, -1)
        for s in np.unique(sps)[::-1]:
            f[d[:, sps == s].any(1)] = s
        for s in np.unique(f[f >= 0]):
            first[int(s)] += int((f == s).sum())
        kept += int((f == -1).sum())
    phi = np.array([1 - sum(v for s, v in first.items() if s < k) / shots for k in range(ns)])
    kh_sim = kept / shots
    rounds = [range(0, 10), range(10, 14), range(14, 24)] + [range(14 + 10 * r, 24 + 10 * r) for r in range(1, 7)]
    names = ["BC(5,7) switch", "double check", "BC(5,13) round 1"] + [f"BC(5,13) round {r}" for r in range(2, 8)]
    vbar = 0.0
    print(f"shots {shots} seed {seed}; hard retention sim {kh_sim:.6f} vs measured {KAPPA_H:.6f} "
          f"(ratio {kh_sim / KAPPA_H:.5f})")
    for nm, rg in zip(names, rounds):
        nq = len(set().union(*[steps[k]["live"] for k in rg]))
        ph = phi[rg[0]] if rg[0] < 24 else KAPPA_H
        vbar += nq * ph
        print(f"  {nm:18s} steps {rg[0]:2d}-{rg[-1]:2d}  N_q {nq:3d}  phi {ph:.5f}")
    print(f"Vbar2 = {vbar:.2f};  V1 = {V1:.3f}")
    for lab, k in (("operating point", KAPPA_OP), ("hard only", KAPPA_H)):
        print(f"  {lab:15s} kappa {k:.6f}: V_T = {V1 / k:.1f} + {vbar / (TWO_L * k):.1f} = {V1 / k + vbar / (TWO_L * k):.1f}")
    xb = lambda st: bool(st["resets"] & {"RX"} or st["meas"] & {"MX"})
    labels = sc.params["step_labels"]
    # The CX steps bc7:cx4 (cat RX) and bc13r1:cx5 (root MX) stay one layer; a round's
    # reset/measure steps count two even when cat CX gates are slotted into them (as in the
    # megaquop round's 12-layer schedule)
    wl = [2 if xb(st) and ":cx" not in lab else 1 for st, lab in zip(steps, labels)]
    layers = sum(wl)
    vl = sum(len(steps[k]["live"]) * wl[k] * phi[k] for k in range(ns))
    print(f"qubit*layers: {layers} layers after Stage 1; {vl:.1f} per shot; L1 = {L1:.1f}; "
          f"V_T,L = {L1 / KAPPA_OP:.0f} + {vl / (TWO_L * KAPPA_OP):.0f} = {L1 / KAPPA_OP + vl / (TWO_L * KAPPA_OP):.0f}")


if __name__ == "__main__":
    main()
