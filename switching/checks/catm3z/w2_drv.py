# Weight-1 / weight-2 exact evaluation over all sectors (magna_fast.exhaustive_w2_vec); input and
# output paths passed as arguments. Driven as a subprocess by catm3z_verify.py.
"""Usage: w2_drv.py --magna <f> --out <json> [--nobs 10] [--workers 4]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

_MA = Path(__file__).resolve().parents[3] / "magna_accel"  # magna_accel/ (this file lives in switching/checks/catm3z/)
sys.path.insert(0, str(_MA))
import magna_fast as mf
assert Path(mf.__file__).resolve().parent == _MA.resolve(), mf.__file__
ap = argparse.ArgumentParser(); ap.add_argument("--magna", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--nobs", type=int, default=10); ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args(); out = Path(a.out); assert not out.exists(), out
t0 = time.perf_counter()
fc = mf.FastCircuit(a.magna, nobs=a.nobs); fk = mf.FrameKeys(fc)
w = fc.prob / (1 - fc.pcat[fc.cat])
acc1, err1 = fc.evaluate([[i] for i in range(fc.n)])
a0 = fc.p_none * (1 + float(np.sum(w * acc1)))
v = mf.exhaustive_w2_vec(fc, fk, np.stack([np.ones(fc.n), w, fc.prob]), workers=a.workers)
res = dict(magna=a.magna, script=__file__, nobs=a.nobs, n_singles=fc.n, n_pairs=int(round(v["tot"][0])), p_none=fc.p_none,
           A0_used=a0, w1_n_malignant=int((err1 > 0).sum()), w2_n_malignant=v["n_malignant"],
           w2_accept_wrong_mass=v["mass"][1] * fc.p_none, n_hit_class_pairs=len(v["hits"]),
           w1_malignant=[mf._desc(fc, int(i)) for i in np.nonzero(err1 > 0)[0][:50]],
           w2_hits_example=[list(h[5:]) for h in v["hits"][:50]], seconds=time.perf_counter() - t0,
           peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None)
out.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: x for k, x in res.items() if not k.endswith("example")}, default=str))
