# Weight-1 (single-fault) exact evaluation: the cheap first half of checks/catm3z/w2_drv.py (the
# singles pass and the first-order A0), without the weight-2 pair enumeration.
"""Usage: singles_f30.py --magna <f> --out <json> [--nobs 10]

Writes n_singles (the DEM-level single-fault count), p_none, A0 = p_none * (1 + sum_i w_i acc_i)
(the first-order acceptance used as the delta normalizer, identical to w2_drv's A0_used) and the
weight-1 malignant count. Refuses to overwrite."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                   # repository root
_MA = REPO_ROOT / "magna_accel"
sys.path.insert(0, str(_MA))
import magna_fast as mf  # noqa: E402
assert Path(mf.__file__).resolve().parent == _MA.resolve(), mf.__file__

ap = argparse.ArgumentParser()
ap.add_argument("--magna", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--nobs", type=int, default=10)
a = ap.parse_args()
out = Path(a.out)
assert not out.exists(), out
t0 = time.perf_counter()
fc = mf.FastCircuit(a.magna, nobs=a.nobs)
w = fc.prob / (1 - fc.pcat[fc.cat])
acc1, err1 = fc.evaluate([[i] for i in range(fc.n)])
a0 = fc.p_none * (1 + float(np.sum(w * acc1)))
res = dict(magna=a.magna, script=__file__, nobs=a.nobs, n_singles=fc.n, p_none=fc.p_none, A0_used=a0,
           w1_n_malignant=int((err1 > 0).sum()), seconds=time.perf_counter() - t0,
           peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None)
out.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, default=str))
