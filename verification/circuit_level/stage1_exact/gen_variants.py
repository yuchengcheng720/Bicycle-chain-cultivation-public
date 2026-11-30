"""Generate circuit snapshots for the three d=3 check variants (double / zflag / single2).

    python gen_variants.py --out <dir> [--p 1e-3] [--noise uniform] [--style unitary]

For each check this writes into <dir>:
  <check>_<noise>_S.stim   the S-surrogate noisy circuit text,
  <check>_<noise>_T.txt    the exact-T version of the same text (exact_t_mode),
  <check>_<noise>.meta.json  detector/qubit counts, text md5s, module-code md5s.

The circuits are built by the shipped steane_code_cultivation module with the "gen" schedule
pinned explicitly (the module default is the "compact" schedule of the Stage-1 circuit of
App. E.4; see gen.py for the compact variants used by the weight-3 exact run).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOD = HERE.parents[2] / "steane_code_cultivation"
sys.path.insert(0, str(MOD))
import exact_t_mode as tm  # noqa: E402
import injection_circuit as ic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--p", type=float, default=1e-3)
ap.add_argument("--noise", default="uniform", choices=ic.NOISE_MODELS)
ap.add_argument("--style", default="unitary", choices=ic.INJECT_STYLES)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
md5 = lambda b: hashlib.md5(b).hexdigest()  # noqa: E731
code = {f.name: md5(f.read_bytes()) for f in sorted(MOD.glob("*.py"))}
for chk in ic.CHECKS:
    n = ic.make_cultivation_circuit(inject_style=a.style, check=chk, schedule="gen")
    nz = ic.make_noisy_circuit(n, p=a.p, noise=a.noise)
    s = str(nz) + "\n"
    t = tm.to_t_mode_text(str(nz))
    tag = f"{chk}_{a.noise}" + ("" if a.style == "unitary" else f"_{a.style}")
    for name, text in ((f"{tag}_S.stim", s), (f"{tag}_T.txt", t), (f"{tag}.meta.json", None)):
        if (out / name).exists():
            raise SystemExit(f"{out / name} already exists, refusing to overwrite")
    (out / f"{tag}_S.stim").write_text(s)
    (out / f"{tag}_T.txt").write_text(t)
    meta = dict(tag=tag, check=chk, noise=a.noise, style=a.style, p=a.p, num_qubits=n.num_qubits,
                num_detectors=n.num_detectors, num_observables=n.num_observables,
                S_md5=md5(s.encode()), T_md5=md5(t.encode()), code_md5=code)
    (out / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1))
    print(tag, n.num_qubits, n.num_detectors, meta["T_md5"])
