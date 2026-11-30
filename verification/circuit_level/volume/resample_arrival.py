"""Fixed-seed detector-event resample of the stage-1 double-check arrival fractions.

Method: build the stage-1 circuit (injection_circuit defaults), apply the
uniform noise model at p = 1e-3, group the detectors by the body step (or the tail
readout) at which their last supporting measurement completes, and count over the
sampled shots the fraction with no detector completed so far having fired. The
events are sampled with stim's compile_detector_sampler: detection events, not
raw measurement results (the circuit has 23 measurements and 22 detectors, and
only 8 of the first 22 measurement columns happen to equal detection events).
REFERENCE holds the survival constants (from a 2e6-shot stim sample of the same circuit) after steps 19/25/33/40/41/readout,
0.99689/0.84840/0.81136/0.78868/0.71834/0.67504; the cost model
(count_stage1_live.py, S1_ROUNDS) uses s_25 = 0.84840 and s_33 = 0.81136, which
the paper (App. E) rounds to 0.848 and 0.811. The script asserts that the
resampled s_25 and s_33 lie within 3 sigma of these constants. The exact
fractions (kept/total integers) are recorded in out/resample_arrival.json.

Usage: python resample_arrival.py [shots]   (default 2000000)
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = ROOT / "steane_code_cultivation"
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
import injection_circuit as inj  # noqa: E402
import numpy as np  # noqa: E402

SEED = 20261015                # fixed seed (as in the shipped out/resample_arrival.json)
SHOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
P = 1e-3
REFERENCE = {19: 0.99689, 25: 0.84840, 33: 0.81136, 40: 0.78868, 41: 0.71834, "readout": 0.67504}

c = inj.make_cultivation_circuit()            # defaults: unitary / Y / zflag / compact
coords, head, ticks, tail, anns, nmeas = c._parts

# measurement id -> completion location; body steps keyed by 1-based step number,
# tail groups keyed by "readout"
mwhere = {}
for k, (ins, ids) in enumerate(tail):
    for i in ids:
        mwhere[i] = "readout"
for k, ops in enumerate(ticks):
    for n_, qs, mid in ops:
        if mid is not None:
            mwhere[mid] = k + 1

order_key = lambda v: (1, v) if isinstance(v, int) else (2, 0)
det_group = []
for n_, args, recs in anns:
    if n_ != "DETECTOR":
        continue
    det_group.append(max((mwhere[r] for r in recs), key=order_key))
print(f"detectors: {len(det_group)}; completion groups:",
      dict(sorted(((str(g), sum(1 for x in det_group if x == g)) for g in set(det_group)),
                  key=lambda kv: (1, int(kv[0])) if kv[0] != "readout" else (2, 0))))

noisy = inj.make_noisy_circuit(c, p=P)
assert noisy.num_detectors == len(det_group)
coords_of = lambda cir: [tuple(o[2]) for o in cir.flattened_operations() if o[0] == "DETECTOR"]
ticks_of = lambda cir: sum(1 for o in cir.flattened_operations() if o[0] == "TICK")
assert coords_of(noisy) == coords_of(c), "detector order changed under noise emission"
assert ticks_of(noisy) == ticks_of(c), "step structure changed under noise emission"
print(f"noisy circuit: {noisy.num_qubits} qubits, {noisy.num_detectors} detectors, p = {P}")

t0 = time.time()
det = noisy.compile_detector_sampler(seed=SEED).sample(shots=SHOTS)
t_sample = time.time() - t0
assert det.shape == (SHOTS, noisy.num_detectors)

groups = sorted(set(det_group), key=order_key)
fired = np.zeros(SHOTS, bool)
out_rows = {}
for g in groups:
    idx = np.array([i for i, x in enumerate(det_group) if x == g])
    fired |= det[:, idx].any(1)
    kept = int((~fired).sum())
    out_rows[g] = (kept, kept / SHOTS)
    a = REFERENCE.get(g)
    sig = (a * (1 - a) / SHOTS) ** 0.5 if a is not None else float("nan")
    note = (f"reference {a:.5f} ({(kept / SHOTS - a) / sig:+.1f} sigma)") if a is not None else ""
    print(f"survival after {'step ' + str(g) if isinstance(g, int) else g}: {kept}/{SHOTS} = "
          f"{kept / SHOTS:.6f} {note}")

sigma = lambda ref: (ref * (1 - ref) / SHOTS) ** 0.5
for step, ref in ((25, 0.84840), (33, 0.81136)):
    s = out_rows[step][1]
    assert abs(s - ref) <= 3 * sigma(ref), (step, s, ref)
print(f"PASS s_25 = {out_rows[25][1]:.6f} and s_33 = {out_rows[33][1]:.6f} within 3 sigma of the "
      f"reference constants 0.84840/0.81136; seed {SEED}, {SHOTS} shots, sampling {t_sample:.1f}s")

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
p = OUT / "resample_arrival.json"
if p.exists():
    raise SystemExit(f"refusing to overwrite existing output {p}")
p.write_text(json.dumps(dict(seed=SEED, shots=SHOTS, p=P, sampling_seconds=round(t_sample, 2),
                             survival_after={str(g): dict(kept=k, total=SHOTS, fraction=f)
                                             for g, (k, f) in out_rows.items()},
                             reference={str(k): v for k, v in REFERENCE.items()}), indent=1))
print(p)
