"""Route-1 (megaquop) volume: 84 qubits x 12 layers x (1+2*kappa_h) per shot.

Derives the physical qubit count and the per-round layer count from the shipped
route-1 circuit itself, recording the Timeline steps exactly the way the route-2
volume accounting does: the stim route-1 circuit has 90 qubits of which 6 are
noiseless reference ancillas (excluded from the live count), and each of its 3
rounds is 10 steps = 12 layers under the layer rule of App. E.3 (reset step with X-basis
resets = 2 layers, 8 CX steps = 1 layer each, measurement step with X-basis
measurements = 2 layers).

kappa_h is the route-1 hard retention (expected stabilizer rounds paid per shot:
round 1 always, rounds 2 and 3 each at kappa_h). Both retentions are pinned to the
shipped route-1 formal batch data/route1/T/route1_T_l3_p0.001_R3_N500000000_seed20261111:
KAPPA_H = 0.64978413 is its summary.json windows["1"].hard_retention, and
KAPPA_OP = 0.507247798 is the total_retention of the operating point (the end of the
soft-output sweep, curves.csv row W = 1, metric any, confidence g_eff_aug, with
P_block = 2.3657e-6; the paper's kappa = 0.507). They give the paper's
V2 = 84*12*(1+2*kappa_h) = 2317.96 ~ 2318 qubit*layers per shot and the total megaquop cost
    V_T = (L1 + V2/(2*l)) / kappa_op = 2497 ~ 2.5e3,   l = 3,
with the stage-1 volume L1 = 594.3/eta = 880.3 (see count_stage1_live.py), in
qubit*layers per kept logical block.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = ROOT / "switching"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from core import timeline as T  # noqa: E402

REC = {"steps": []}
_commit, _step = T.Timeline.commit, T.Timeline.step


def _rec_step(self):
    self._m_at_open = self.num_measurements
    return _step(self)


def _rec_commit(self, s):
    live0 = set(self.live) - self.quiet          # quiet = noiseless reference ancillas
    resets, meas = set(), set()
    rq = []
    for o in s._ops:
        if o.name in T._RESETS:
            resets.add(o.name)
            rq += list(o.qubits)
        elif o.name in T._MEASURES:
            meas.add(o.name)
    _commit(self, s)
    REC["steps"].append(dict(live=live0 | set(rq), resets=resets, meas=meas))


T.Timeline.step, T.Timeline.commit = _rec_step, _rec_commit
from routes.route1 import build_route1  # noqa: E402

ETA = 0.6751101347
L1 = 594.3 / ETA                              # stage-1 volume per kept state (count_stage1_live.py)
KAPPA_H = 0.64978413                          # route-1 hard retention (pinned; see docstring)
KAPPA_OP = 0.507247798                        # route-1 operating-point logical retention (pinned)
ELL = 3                                       # route-1 block length

sc = build_route1(p=1e-3, p_init=3.356e-7, l=ELL, rounds=3, version="stim")
steps = REC["steps"]
print(f"route-1: {sc.num_qubits} circuit qubits, {len(steps)} steps, {sc.num_detectors} detectors")

n_phys = sorted({len(st["live"]) for st in steps})
assert n_phys == [84], n_phys
n_meas_steps = [k for k, st in enumerate(steps) if st["meas"] & {"MX"}]
assert n_meas_steps == [9, 19, 29], n_meas_steps
rounds = len(n_meas_steps)

layers_per_round = []
for r, last in enumerate(n_meas_steps):
    first = 0 if r == 0 else n_meas_steps[r - 1] + 1
    lay = sum(2 if (steps[k]["resets"] & {"RX"} or steps[k]["meas"] & {"MX"}) else 1
              for k in range(first, last + 1))
    layers_per_round.append(lay)
assert layers_per_round == [12] * rounds, layers_per_round
print(f"physical qubits {n_phys[0]} (90 circuit qubits - 6 noiseless references), "
      f"{rounds} rounds, layers per round {layers_per_round[0]} (reset 2 + 8 CX + measure 2)")

V2 = n_phys[0] * layers_per_round[0] * (1 + 2 * KAPPA_H)
V_T = (L1 + V2 / (2 * ELL)) / KAPPA_OP
print(f"kappa_h = {KAPPA_H} (pinned): V2 = {n_phys[0]}*{layers_per_round[0]}*(1+2*kappa_h) = {V2:.4f} "
      f"qubit*layers per shot (paper 2318)")
print(f"L1 = {L1:.4f} qubit*layers per kept state; V2/(2*l) = {V2 / (2 * ELL):.4f}")
print(f"kappa_op = {KAPPA_OP} (pinned): V_T = (L1 + V2/(2*l))/kappa_op = {V_T:.4f} (paper: ~2.5e3)")
assert round(V2) == 2318, V2
assert round(V_T) == 2497, V_T
print(f"PASS V2 = 2318 qubit*layers/shot, V_T = {round(V_T)} (~2.5e3) qubit*layers per kept logical block")
