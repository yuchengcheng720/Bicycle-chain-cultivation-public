"""Route 2 (check="catm3z", cat-state three-tree CATM3_Z) hard-postselection retention le3: 7 BC13
rounds, all detectors of layer <= 3 postselected, magna true-T exact evaluation (every draw summed
exactly over all measurement branches), 1e6 shots, seed 11. Expected value at these
defaults: le3 = 0.0554385 +/- 0.000229.

Conventions: clifft text converted by magna_accel/to_magna.convert
with POSTSELECT (detectors of layer <= k), task error_observables = all 2l T-basis readouts,
options = DEFAULT_OPTS (below), physical sampling, magna.run(shots, seed). Prints the acceptance
estimate, magna's standard error and a Wilson 95% interval (k = acceptance * shots; magna's
per-draw acceptance can be 0, 1/2 or 1, not a strict 0/1 count, so the Wilson interval is given
with n = shots as an approximation, essentially the same as +/-1.96*SE).

    python -I -B switching/checks/catm3z_le3.py [--shots 1000000] [--seed 11] [--post le3] \
        [--rounds13 7] [--workdir <dir>] [--out <json>]
About 30 s per 1e6 shots, peak RSS around 270 MB. --workdir defaults to a temporary directory
(holds the .magna intermediate, deleted on exit); does not write results/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

SW = Path(__file__).resolve().parents[1]                 # switching module root
MA = SW.parent / "magna_accel"
for p in (str(SW), str(MA)):
    if p not in sys.path:
        sys.path.insert(0, p)
from routes.route2 import build_route2  # noqa: E402
from to_magna import convert  # noqa: E402

DEFAULT_OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12,
                "max_terms": 4096, "history_sampler": "affine_support"}
REF_LE3 = (0.0554385, 0.0002288288117357058)


def wilson(phat: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    d = 1 + z * z / n
    c = (phat + z * z / (2 * n)) / d
    h = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run(post: str = "le3", shots: int = 1_000_000, seed: int = 11, rounds13: int = 7, workdir: str | None = None,
        noise: str = "uniform") -> dict:
    if noise != "uniform":
        raise ValueError(f"noise must be 'uniform', got {noise!r}")
    import magna
    sc = build_route2(p=1e-3, rounds13=rounds13, version="clifft", coords=False)
    assert post.startswith("le")
    k = int(post[2:])
    dets = [i for i, x in enumerate(sc.detector_layer) if x <= k]
    task = {"schema_version": 1, "error_observables": list(range(sc.num_observables))}
    with tempfile.TemporaryDirectory() as td:
        wd = Path(workdir or td)
        wd.mkdir(parents=True, exist_ok=True)
        mpath = wd / f"CATM3_Z_r{rounds13}.{post}.magna"
        mpath.write_text(convert(sc.circuit, dets))
        t0 = time.time()
        comp = magna.compile_circuit(magna.load_circuit(str(mpath)), task=task, options=dict(DEFAULT_OPTS))
        tc = time.time() - t0
        t0 = time.time()
        r = magna.run(comp, shots=shots, seed=seed)
        ts = time.time() - t0
    acc = float(r["estimates"]["acceptance"])
    se = float(r["standard_errors"]["acceptance"])
    lo, hi = wilson(acc, shots)
    return dict(post=post, n_post=len(dets), rounds13=rounds13, shots=shots, seed=seed, status=r["status"],
                acceptance=acc, se=se, wilson95=[lo, hi], error=r["estimates"].get("error"),
                conditional_error=r["estimates"].get("conditional_error"), compile_s=round(tc, 3), sample_s=round(ts, 3),
                peak_rss_MB=(round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
                if resource is not None else None),
                reference_le3=dict(acceptance=REF_LE3[0], se=REF_LE3[1]) if post == "le3" and rounds13 == 7 else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", default="le3")
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rounds13", type=int, default=7)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--noise", choices=("uniform",), default="uniform")
    a = ap.parse_args()
    res = run(a.post, a.shots, a.seed, a.rounds13, a.workdir, a.noise)
    print(f"{res['post']} = {res['acceptance']:.7g} +/- {res['se']:.3g} (magna SE), Wilson 95% "
          f"[{res['wilson95'][0]:.7g}, {res['wilson95'][1]:.7g}], shots {res['shots']} seed {res['seed']} "
          f"rounds13 {res['rounds13']} status {res['status']}, compile {res['compile_s']} s, "
          f"sample {res['sample_s']} s, peak {res['peak_rss_MB']} MB")
    if res["reference_le3"]:
        d = res["acceptance"] - REF_LE3[0]
        print(f"reference le3 = {REF_LE3[0]} +/- {REF_LE3[1]:.3g}; diff {d:+.3g}")
    if a.out:
        out = Path(a.out)
        assert not out.exists(), out
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
