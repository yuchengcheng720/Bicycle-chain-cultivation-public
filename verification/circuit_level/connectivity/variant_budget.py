"""Full fault-tolerance acceptance of a nearest-neighbor cat-tree variant (recomputes the
acceptance / error columns of out/variants/key_numbers.json).

For each --spec, in order (a step whose output exists is skipped, so the run resumes):
  1. verify_tree.py --full: circuits, noise-model checks, proof, p0, the brute gate / weights 1-2 /
     weight 3 on the check segment and the full circuit, the 7-round le3 retention;
  2. weight 4 (Delta_4): ../dcheck_deltas/w4x.py, check segment --buckets 0, full circuit --buckets 4;
  3. dZbar weights 1-3: ../dcheck_deltas/zbar123b.py, check segment ring 0 and the full circuit (10 rings);
  4. dZbar weight 4: ../dcheck_deltas/zbar4.py, ring 0 (gate ring 0, --buckets 8), the same convention as
     the reference (ring 0 only, extrapolated x 10).
The tools are the shipped scripts (md5s recorded in the summary) and the procedure is the one
../dcheck_deltas/run_deltas.py applies to the current CATM3_Z tree.

    python -I -B variant_budget.py --work <dir> --spec <spec> [--spec <spec> ...] [--quick | --chk-only]

--quick: step 1 only, without --full (the platform gate; use --spec ref, about 2 minutes).
--chk-only: step 1 without --full, then only the check-segment weight 4 and dZbar ring 0 (about 10 minutes).
The per-spec results go to <work>/<spec with ':' -> '_'>/ and a run summary to
<work>/variant_summary_<time>_<specs>_<pid>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DD = HERE.parent / "dcheck_deltas"
TOOLS = dict(
    verify_tree=HERE / "verify_tree.py",
    w4x=DD / "w4x.py",
    zbar123b=DD / "zbar123b.py",
    zbar4=DD / "zbar4.py",
)
PY = [sys.executable, "-I", "-B"]
TIME = ["/usr/bin/time", "-f", "peak_%MKB_%es"] if Path("/usr/bin/time").exists() else []
T2 = "CATM3_Z_r2"
TAG = "CATM3_Z"   # --tag of zbar123b / zbar4: the keep-E file is <TAG>_r2_keepE.base.magna


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def jl(p):
    return json.loads(Path(p).read_text())


def run(name, cmd, outp: Path, logdir: Path, rec: dict):
    log = logdir / f"{name}.log"
    if Path(outp).exists():
        rec[name] = "skip (output exists)"
        return
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
    with open(log, "w") as fh:
        r = subprocess.run(TIME + [str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
    rec[name] = dict(rc=r.returncode, seconds=round(time.time() - t0, 1), log=log.read_text().splitlines()[-1][:200])
    if r.returncode != 0:
        raise RuntimeError(f"{name} failed ({r.returncode}), see {log}")


def tag_of(spec: str) -> str:
    return spec.replace(":", "_")


def one(spec: str, work: Path, quick: bool, chk_only: bool = False) -> dict:
    D = work / tag_of(spec)
    circ, mg, res = D / "circ", D / "mg", D / "res"
    rec: dict = {}
    # 1. verify_tree (resumable itself; when summary.json exists it writes summary_<time>.json instead)
    if not (D / "summary.json").exists():
        cmd = PY + [TOOLS["verify_tree"], "--out", D, "--spec", spec] + ([] if quick or chk_only else ["--full"])
        D.mkdir(parents=True, exist_ok=True)
        run("verify_tree", cmd, D / "summary.json", D, rec)
    vs = jl(D / "summary.json")
    rec["verify_pass"] = vs["pass"]
    if not vs["pass"] or quick:
        return rec
    base, chk = mg / f"{T2}.base.magna", mg / f"{T2}_chkop.base.magna"
    meta, clifft = circ / f"{T2}.meta.json", circ / f"{T2}.clifft.txt"
    # 2. weight 4
    for sec, mf, nb in (("chk", chk, 0),) + (() if chk_only else (("full", base, 4),)):
        w2, w3, w4 = res / f"w2_{sec}.json", res / f"w3_{sec}.json", res / f"w4_{sec}.json"
        run(f"w4_{sec}", PY + [TOOLS["w4x"], "--magna", mf, "--nobs", 10, "--w2x", w2, "--w3x", w3, "--A0",
                               jl(w2)["A0_used"], "--buckets", nb, "--workers", 1, "--out", w4], w4, res, rec)
    # 3. dZbar weights 1-3
    zc, zf = res / "zbar123b_chk_r0.json", res / "zbar123b_full.json"
    run("zbar123b_chk_r0", PY + [TOOLS["zbar123b"], "--tag", TAG, "--clifft", clifft, "--meta", meta, "--base", base,
                                 "--chk-base", chk, "--w2", res / "w2_chk.json", "--sec", "chk", "--mgdir", mg,
                                 "--out", zc, "--rings", "0", "--gate2-rings", "0", "--gate2-row-frac", 0.01,
                                 "--gate3-rings", "0"], zc, res, rec)
    if chk_only:
        return rec
    run("zbar123b_full", PY + [TOOLS["zbar123b"], "--tag", TAG, "--clifft", clifft, "--meta", meta, "--base", base,
                               "--w2", res / "w2_full.json", "--sec", "full", "--mgdir", mg, "--out", zf,
                               "--gate2-rings", "0", "--gate2-row-frac", 0.002, "--gate3-rings", "0"], zf, res, rec)
    # 4. dZbar weight 4 (ring 0)
    z4 = res / "zbar4_full.json"
    run("zbar4_full", PY + [TOOLS["zbar4"], "--tag", TAG, "--magna", mg / f"{TAG}_r2_keepE.base.magna", "--meta", meta,
                            "--w2", res / "w2_full.json", "--ref", zf, "--parts", res / "zbar4_full_parts", "--out", z4,
                            "--rings", "0", "--gate-ring", "0", "--buckets", 8], res / "zbar4_full_parts" / "ring0.json",
        res, rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--chk-only", action="store_true",
                    help="step 1 without --full, then only the check-segment weight 4 and dZbar ring 0")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    S = dict(script=Path(__file__).name, script_md5=md5(__file__),
             python=sys.version.split()[0], quick=a.quick, chk_only=a.chk_only, p=1e-3,
             tool_md5={k: md5(v) for k, v in TOOLS.items()}, specs={})
    for spec in a.spec:
        try:
            S["specs"][spec] = one(spec, work, a.quick, a.chk_only)
        except Exception as e:  # noqa: BLE001
            S["specs"][spec] = dict(error=repr(e)[:500])
            print("FAIL", spec, e, flush=True)
    # spec list and process id in the name: two runs finishing in the same second must not collide
    stem = f"variant_summary_{time.strftime('%Y%m%dT%H%M%S')}_{'+'.join(tag_of(s) for s in a.spec)}_{os.getpid()}"
    out = work / f"{stem}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists, refusing to overwrite")
    out.write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str))
    print("summary:", out)
    if not all(r.get("verify_pass") and "error" not in r for r in S["specs"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
