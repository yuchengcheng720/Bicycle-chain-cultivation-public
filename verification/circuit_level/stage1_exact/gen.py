"""Generate the true-T .magna circuits for the weight<=3 exact run: double/zflag x gen/compact
schedules (all built read-only through the shipped steane_code_cultivation module).

    python gen.py <outdir>

Writes <outdir>/<check>_<schedule>_S.stim, _T.txt, _T.magna and meta.json. The gen-schedule texts
use the module's "gen" schedule; the compact-schedule ones are the Stage-1 circuit of App. E.4
(module default check="zflag", schedule="compact").
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "steane_code_cultivation"))
sys.path.insert(0, str(ROOT / "magna_accel"))
import exact_t_mode as etm  # noqa: E402
import injection_circuit as ic  # noqa: E402
import to_magna as tm  # noqa: E402

md5 = lambda b: hashlib.md5(b).hexdigest()  # noqa: E731
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
meta_all = {}
for chk in ("double", "zflag"):
    for schedule in ("gen", "compact"):
        n = ic.make_cultivation_circuit(inject_style="unitary", check=chk, schedule=schedule)
        nz = ic.make_noisy_circuit(n, p=1e-3, noise="uniform")
        s = str(nz)
        t = etm.to_t_mode_text(s)
        assert n.num_detectors == tm.count_detectors(t)
        m = tm.to_magna(t)
        tag = f"{chk}_{schedule}"
        for name in (f"{tag}_S.stim", f"{tag}_T.txt", f"{tag}_T.magna"):
            if (out / name).exists():
                raise SystemExit(f"{out / name} already exists, refusing to overwrite")
        (out / f"{tag}_S.stim").write_text(s + "\n")
        (out / f"{tag}_T.txt").write_text(t)
        (out / f"{tag}_T.magna").write_text(m)
        meta_all[tag] = dict(num_qubits=n.num_qubits, num_detectors=n.num_detectors, num_observables=n.num_observables,
                             S_md5=md5((s + "\n").encode()), T_md5=md5(t.encode()), magna_md5=md5(m.encode()))
        print(tag, meta_all[tag])
if (out / "meta.json").exists():
    raise SystemExit(f"{out / 'meta.json'} already exists, refusing to overwrite")
(out / "meta.json").write_text(json.dumps(meta_all, indent=1))
