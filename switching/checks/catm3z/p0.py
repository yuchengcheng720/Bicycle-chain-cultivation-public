# Exact p=0 (zero-fault draw) acceptance/error check on a .magna circuit; driven as a subprocess
# by catm3z_verify.py.
"""Acceptance and error under magna's exact evaluation at p=0 (expected 1 and 0); writes a json.
For a given fault set magna sums over all measurement branches exactly, so acceptance = 1 means
"every legal measurement branch is accepted".

    python -I p0.py --magna X.base.magna --nobs 10 --out p0.json
"""
import argparse
import json
import random
from pathlib import Path

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

import magna
from magna.file_api import NoiseDraw

OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12, "max_terms": 4096}
ap = argparse.ArgumentParser()
ap.add_argument("--magna", required=True)
ap.add_argument("--nobs", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not Path(a.out).exists(), a.out
comp = magna.compile_circuit(magna.load_circuit(a.magna), task={"schema_version": 1, "error_observables": list(range(a.nobs))},
                             options=OPTS)
r = comp.sample(random.Random(1), noise=NoiseDraw(gates={}, report_flips=()))
res = dict(magna=a.magna, script=__file__, nobs=a.nobs, acceptance=float(r["acceptance"]), error=float(r["error"]),
           peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
