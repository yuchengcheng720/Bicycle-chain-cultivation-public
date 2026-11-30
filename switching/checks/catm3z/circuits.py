"""Circuit and meta generation for check="catm3z" (meta fields as in the pinned reference circuit
set: step_labels, tick_offset, roles, detector_layer, num_detectors, num_observables, params...),
plus a p=0 stim determinism check. Refuses to overwrite existing outputs.

    python -I switching/checks/catm3z/circuits.py --out <dir> --rounds13 2 --tag CATM3_Z_r2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SW = Path(__file__).resolve().parents[2]                 # switching/
if str(SW) not in sys.path:
    sys.path.insert(0, str(SW))
from routes.route2 import build_route2, catm3z_context, catm3z_roles  # noqa: E402

FILES = ["routes/route2.py", "core/double_check.py", "core/boundaries.py", "core/codes.py", "core/detectors.py",
         "core/rounds.py", "core/timeline.py"]


def md5s() -> dict:
    return {f: hashlib.md5((SW / f).read_bytes()).hexdigest() for f in FILES}


def make(rounds13: int, p: float = 1e-3, tag: str = "CATM3_Z", stim: bool = True, noise: str = "uniform",
         p_init: float | None = None) -> dict:
    """Returns dict(clifft=text, stim=text or None, meta=dict). coords=False and p_init default as
    in the pinned reference circuits. noise accepts only "uniform" (anything else raises
    ValueError); with "uniform" the noise keyword is not passed to the builder, so the circuits
    and meta are byte-identical to the reference. p_init: None = builder default."""
    if noise != "uniform":
        raise ValueError(f"noise must be 'uniform', got {noise!r}")
    kw = dict(p=p, l=5, rounds13=rounds13, coords=False)
    if p_init is not None:
        kw["p_init"] = p_init
    cl = build_route2(version="clifft", **kw)
    st_text, det_ok, det_err = None, None, None
    if stim:
        st = build_route2(version="stim", **kw)
        try:
            st.circuit.detector_error_model()
            det_ok = True
        except Exception as e:  # noqa: BLE001
            det_ok, det_err = False, str(e)[:500]
        st_text = str(st.circuit) + "\n"
    params = {k: v for k, v in cl.params.items() if k != "step_labels"}
    roles = catm3z_roles(catm3z_context(5))
    meta = dict(tag=tag, build_kwargs=kw, md5=md5s(), stim_deterministic=det_ok, stim_det_error=det_err,
                detector_layer=[int(x) for x in cl.detector_layer], stim_detector_layer=[int(x) for x in cl.detector_layer],
                num_detectors=cl.num_detectors, num_observables=cl.num_observables, num_qubits=cl.num_qubits,
                params=params, roles={str(k): v for k, v in roles.items()}, step_labels=cl.params["step_labels"],
                tick_offset=cl.circuit.splitlines().count("TICK") - cl.params["num_steps"],
                clifft_md5=hashlib.md5(cl.circuit.encode()).hexdigest(),
                stim_md5=hashlib.md5(st_text.encode()).hexdigest() if st_text else None)
    return dict(clifft=cl.circuit, stim=st_text, meta=meta)


def write(out: Path, rounds13: int, tag: str, stim: bool = True, noise: str = "uniform",
          p_init: float | None = None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in (".clifft.txt", ".stim.txt", ".meta.json"):
        assert not (out / f"{tag}{ext}").exists(), out / f"{tag}{ext}"
    r = make(rounds13, tag=tag, stim=stim, noise=noise, p_init=p_init)
    (out / f"{tag}.clifft.txt").write_text(r["clifft"], encoding="utf-8", newline="\n")
    if r["stim"] is not None:
        (out / f"{tag}.stim.txt").write_text(r["stim"], encoding="utf-8", newline="\n")
    (out / f"{tag}.meta.json").write_text(json.dumps(r["meta"], indent=1, ensure_ascii=False, default=str),
                                          encoding="utf-8", newline="\n")
    return r["meta"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds13", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-stim", action="store_true")
    ap.add_argument("--noise", choices=("uniform",), default="uniform")
    ap.add_argument("--p-init", type=float, default=None)
    a = ap.parse_args()
    m = write(Path(a.out), a.rounds13, a.tag, stim=not a.no_stim, noise=a.noise, p_init=a.p_init)
    print(a.tag, m["num_detectors"], m["num_qubits"], "steps", m["params"]["num_steps"], "check_steps",
          m["params"]["check_steps"], "stim_det", m["stim_deterministic"], "clifft_md5", m["clifft_md5"],
          "stim_md5", m["stim_md5"])


if __name__ == "__main__":
    main()
