"""F30 hard-postselection retention le1/le2/le3 on the 7-round circuit: magna true-T exact
evaluation, 1e6 shots, seed 11 (the acceptance-pipeline conventions: clifft text converted by
magna_accel.to_magna.convert with POSTSELECT on the detectors of layer <= k, task
error_observables = all 10 T-basis readouts, physical sampling magna.run(shots, seed)).

Writes <out> as a json list with one record per post level (keys post, shots, seed, rounds13,
n_post, status, estimates{acceptance, error, conditional_error}, standard_errors{acceptance});
refuses to overwrite. Reference values (identical circuit bytes, 1e6 shots, seed 11):
le1 0.337675 +/- 0.000473, le2 0.163966 +/- 0.000367, le3 0.03840525 +/- 0.000192.

    python -I acc_f30.py --workdir <dir> [--post le1,le2,le3] [--shots 1000000] [--seed 11] --out acc_r7.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                               # repository root
sys.path.insert(0, str(HERE))                             # -I mode: the script dir is not on sys.path
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT / "magna_accel"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fbuild  # noqa: E402
from to_magna import convert  # noqa: E402

DEFAULT_OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12,
                "max_terms": 4096, "history_sampler": "affine_support"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True, help="holds the per-level .magna intermediates")
    ap.add_argument("--post", default="le1,le2,le3")
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rounds13", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), out
    import magna
    sc, _roles, _sched = fbuild.build(p=1e-3, p_init=3.356e-7, l=5, rounds13=a.rounds13,
                                      version="clifft", coords=False)
    wd = Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    records = []
    for post in a.post.split(","):
        assert post.startswith("le")
        k = int(post[2:])
        dets = [i for i, x in enumerate(sc.detector_layer) if x <= k]
        mpath = wd / f"F30_r{a.rounds13}.{post}.magna"
        assert not mpath.exists(), mpath
        mpath.write_text(convert(sc.circuit, dets))
        task = {"schema_version": 1, "error_observables": list(range(sc.num_observables))}
        t0 = time.time()
        comp = magna.compile_circuit(magna.load_circuit(str(mpath)), task=task, options=dict(DEFAULT_OPTS))
        tc = time.time() - t0
        t0 = time.time()
        r = magna.run(comp, shots=a.shots, seed=a.seed)
        ts = time.time() - t0
        records.append(dict(post=post, n_post=len(dets), rounds13=a.rounds13, shots=a.shots, seed=a.seed,
                            status=r["status"], estimates=r["estimates"], standard_errors=r["standard_errors"],
                            compile_s=round(tc, 3), sample_s=round(ts, 3)))
        print(post, r["estimates"]["acceptance"], "+/-", r["standard_errors"]["acceptance"],
              f"(compile {tc:.1f} s, sample {ts:.1f} s)", flush=True)
    out.write_text(json.dumps(records, indent=1, default=str))


if __name__ == "__main__":
    main()
