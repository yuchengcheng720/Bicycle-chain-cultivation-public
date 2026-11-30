"""Stage-1 cultivation circuit volume accounting (paper App. E.3 conventions).

Builds the Stage-1 circuit of App. E.4 (Y-basis unitary injection, z-flag double check,
compact schedule = the shipped module's defaults) and counts:
  * live qubits per round (paper: 13, 14, 15, 15),
  * total gate layers under the layer rule of App. E.3, where a step containing an X-basis
    reset or measurement costs 2 layers and any other step 1 (paper: 51),
  * qubit*layers per attempt L1 = sum over rounds r of s_r * (sum over steps in r of
    live(step) * w(step)), with round-entry survivals S1_ROUNDS = (1, 1, 0.84840,
    0.81136) (594.3; the paper quotes 594), and per kept state L1/eta with eta = 0.6751101347
    (880.3; the paper quotes 594/eta = 880).

Round boundaries (1-based body steps) in the paper (App. E.3, Fig. 9): injection 1-15,
stabilizer round 16-25, first half of the double check 26-33, second half 34-41.
ROUND_ENDS below uses this split (per-round layers 19/12/10/10). live(step) counts the qubits present
when the step runs (a measurement step still occupies the qubits it measures); the
per-round live count is the maximum over the round's steps. The step-19 discard
(survival 0.99689) falls inside the stabilizer round and is taken as 1 in S1_ROUNDS,
as in the paper's formula.
"""
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = ROOT / "steane_code_cultivation"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
import injection_circuit as inj  # noqa: E402

S1_ROUNDS = (1.0, 1.0, 0.84840, 0.81136)     # round-entry survivals (the paper rounds them to 0.848, 0.811)
ETA = 0.6751101347                           # kept fraction incl. noiseless readout
ROUND_ENDS = (15, 25, 33, 41)                # 1-based inclusive last step per round

c = inj.make_cultivation_circuit()           # defaults: unitary / Y / zflag / compact
coords, head, ticks, tail, anns, nmeas = c._parts
print(f"circuit: {c.num_qubits} qubits, {len(head)} head + {len(ticks)} body steps + "
      f"{len(tail)} tail MPP groups, {c.num_detectors} detectors, {c.num_observables} observables")

live = set()
steps = []                                    # (1-based, live_during, live_after, xb)
for k, ops in enumerate(ticks):
    kinds = defaultdict(set)
    for n_, qs, mid in ops:
        kinds[n_].update(qs)
    resets = kinds.get("R", set()) | kinds.get("RX", set())
    meas = kinds.get("M", set()) | kinds.get("MX", set())
    during = live | resets
    live = during - meas
    xb = bool(kinds.get("RX")) or bool(kinds.get("MX"))
    steps.append((k + 1, during, live, xb))
    print(f"step {k+1:2d}: {' '.join(f'{n_}x{len(qs)}' for n_, qs in sorted(kinds.items()))} "
          f"live_during={len(during)} live_after={len(live)} w={'2' if xb else '1'}")

assert len(ticks) == 41 and sum(1 for _, _, _, xb in steps if xb) == 10
layers_total = 41 + 10
assert layers_total == 51
print(f"body steps 41, X-basis steps 10, total layers {layers_total}")

bounds = [0] + list(ROUND_ENDS)
per_round = []
for r in range(4):
    seg = [st for st in steps if bounds[r] < st[0] <= bounds[r + 1]]
    nq = max(len(st[1]) for st in seg)
    lay = sum(2 if st[3] else 1 for st in seg)
    ql = sum(len(st[1]) * (2 if st[3] else 1) for st in seg)
    per_round.append((nq, lay, ql))
    print(f"round {r+1} (steps {bounds[r]+1}-{bounds[r+1]}): live max {nq}, layers {lay}, "
          f"qubit*layers {ql}, survival {S1_ROUNDS[r]}")
assert [p[0] for p in per_round] == [13, 14, 15, 15], per_round
assert [p[1] for p in per_round] == [19, 12, 10, 10], per_round
assert sum(p[1] for p in per_round) == 51

# round-boundary sanity: rounds 2-4 end in an X-basis measurement step
assert all(steps[e - 1][3] for e in ROUND_ENDS[1:])

L1 = sum(s * p[2] for s, p in zip(S1_ROUNDS, per_round))
L1_kept = L1 / ETA
print(f"L1 = {L1:.6f} qubit*layers per attempt (paper: 594)")
print(f"L1/eta = {L1_kept:.6f} qubit*layers per kept state (paper: 880)")
assert round(L1, 1) == 594.3, L1
assert round(L1_kept, 1) == 880.3, L1_kept
print(f"PASS live 13/14/15/15, layers 51, L1 594.3 qubit*layers/attempt, {int(L1_kept)} qubit*layers/kept")
