"""Circuit and meta generation for the F30 group (the flagged CATM3_Z; meta fields as in the
switching module's checks/catm3z/circuits.py: step_labels, tick_offset, roles, detector_layer,
num_detectors, num_observables, params...), plus the p=0 stim determinism check and the fbuild
schedule check. Refuses to overwrite existing outputs.

    python -I gen_f.py --out <dir> --rounds13 2 --tag F30_r2 [--flags fano013] [--no-stim]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                               # repository root
sys.path.insert(0, str(HERE))                             # -I mode: the script dir is not on sys.path
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fbuild  # noqa: E402  (same directory; inserts the switching paths itself)

SW = REPO_ROOT / "switching"
FILES = ["routes/route2.py", "core/double_check.py", "core/boundaries.py", "core/codes.py", "core/detectors.py",
         "core/rounds.py", "core/timeline.py", "core/flag_rounds.py"]


def md5s() -> dict:
    return {f: hashlib.md5((SW / f).read_bytes()).hexdigest() for f in FILES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds13", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--flags", default="fano013")
    ap.add_argument("--no-stim", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in (".clifft.txt", ".stim.txt", ".meta.json"):
        assert not (out / f"{a.tag}{ext}").exists(), out / f"{a.tag}{ext}"
    before = md5s()
    kw = dict(p=1e-3, p_init=3.356e-7, l=5, rounds13=a.rounds13, coords=False, flags=a.flags)
    cl, roles, sched = fbuild.build(version="clifft", **kw)
    assert sched["ok"], sched["conflicts"]
    det_ok, det_err = None, None
    if not a.no_stim:
        st, _, _ = fbuild.build(version="stim", **kw)
        try:
            st.circuit.detector_error_model()
            det_ok = True
        except Exception as e:  # noqa: BLE001
            det_ok, det_err = False, str(e)[:500]
        (out / f"{a.tag}.stim.txt").write_text(str(st.circuit) + "\n", encoding="utf-8", newline="\n")
    after = md5s()
    (out / f"{a.tag}.clifft.txt").write_text(cl.circuit, encoding="utf-8", newline="\n")
    params = {k: v for k, v in cl.params.items() if k != "step_labels"}
    meta = dict(tag=a.tag, args=vars(a), build_kwargs=kw, md5=after, md5_changed_during_build=before != after,
                stim_deterministic=det_ok, stim_det_error=det_err, sched=sched,
                detector_layer=[int(x) for x in cl.detector_layer],
                stim_detector_layer=[int(x) for x in cl.detector_layer],
                num_detectors=cl.num_detectors, num_observables=cl.num_observables, num_qubits=cl.num_qubits,
                params=params, roles={str(k): v for k, v in roles.items()}, step_labels=cl.params["step_labels"],
                tick_offset=cl.circuit.splitlines().count("TICK") - cl.params["num_steps"],
                clifft_md5=hashlib.md5(cl.circuit.encode()).hexdigest(),
                stim_md5=hashlib.md5((out / f"{a.tag}.stim.txt").read_bytes()).hexdigest()
                if not a.no_stim else None)
    (out / f"{a.tag}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str),
                                           encoding="utf-8", newline="\n")
    print(a.tag, cl.num_detectors, cl.num_qubits, "steps", cl.params["num_steps"], "check_steps",
          cl.params["check_steps"], "flag_detectors", cl.params["n_flag_detectors"], "stim_det", det_ok,
          "sched_ok", sched["ok"], "clifft_md5", meta["clifft_md5"],
          "md5 stable" if before == after else "SWITCHING MD5 CHANGED DURING BUILD")


if __name__ == "__main__":
    main()
