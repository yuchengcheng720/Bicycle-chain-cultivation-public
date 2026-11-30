"""F30 acceptance pipeline (the flagged CATM3_Z): circuit generation and byte-comparison against
the pinned reference circuits, then the exact-decision stages, all tools from the switching
module's checks/catm3z package and magna_accel:

  1. generate rounds13 = 2 clifft / stim / meta (p = 1e-3, p_init = 3.356e-7, coords = False) ->
     md5 against the pinned reference; stim p = 0 determinism; mk_magna (E(p_init) lines dropped,
     all detectors postselected) -> p0 (magna exact, acceptance 1 / error 0 expected)
  2. noise-model checks R1-R6 (noise_audit.py; r2 and r7); check-segment filter (mk_checkonly_acc)
  3. singles (weight-1 exact evaluation: n_singles / p_none / A0, the DEM-level numbers) and the
     brute gate on both segments
  4. weight 1/2 (w2_drv) and weight 3 (w3x_all) on the check segment and the full circuit; the
     full-circuit weight-3 malignancy must be 0 (the unflagged baseline has 70 in bc7:cx2, the
     flags remove them; weight 4 malignancy is nonzero, so the circuit-level magic distance is 4)
  5. the 7-round retention le1/le2/le3 (1e6 shots, seed 11) via acc_f30.py
  6. --opt: the weight-4 enumeration (dcheck_deltas/w4x.py) and dZbar (dcheck_deltas/zbar123b.py)

Stages whose output already exists are skipped (resumable); at the end writes <out>/summary.json
(or summary_<timestamp>.json if that exists) and prints the gate verdicts;
the exit status is 1 when any gate fails. --cheap stops after the
noise-model checks, the singles numbers and the check-segment brute gate.

    python -I -B val_f.py --out <dir> [--workers 1] [--cheap] [--screen] [--skip-acc] [--skip-w4] [--opt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]                               # repository root
sys.path.insert(0, str(HERE))                             # -I mode: the script dir is not on sys.path
for _p in (str(REPO_ROOT / "switching"), str(REPO_ROOT / "magna_accel"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CM = REPO_ROOT / "switching" / "checks" / "catm3z"
DELTA = REPO_ROOT / "verification" / "circuit_level" / "dcheck_deltas"
PY = [sys.executable, "-I", "-B"]
# /usr/bin/time exists only on POSIX; without it the stage subprocesses run untimed.
TIME = ["/usr/bin/time", "-f", "peak_%MKB_%es"] if Path("/usr/bin/time").exists() else []
NOBS = 10
# Pinned reference circuit md5s (expected values).
REF_MD5 = {"r2": "568a5f7d1108ef1bad0319e610b27c2b", "r7": "8bcfd3450a9e08e5e848f361bd57ea54"}
# Pinned reference acceptance numbers (expected values; see the group README).
REF = dict(n_detectors_r2=483, num_qubits=365, n_singles_full=50967, A0_full=6.675495087609157e-3,
           n_singles_chk=6747, A0_chk=0.46809910462352755, w3_full_malignant=0,
           w4_full_malignant=3468463, delta4_full=1.825e-10,
           acc_r7=dict(le1=(0.337675, 0.0004729), le2=(0.163966, 0.0003671), le3=(0.03840525, 0.0001922)))


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def jl(p: Path):
    return json.loads(p.read_text())


def peak_kb(log: Path):
    for ln in reversed(log.read_text().splitlines()):
        if ln.startswith("peak_"):
            return int(ln.split("_")[1][:-2])
    return None


def step_of_ops(magna_path: Path, meta: dict, ops: set) -> dict:
    """magna instruction index -> step label (as in checks/catm3z_verify)."""
    import magna
    ins = magna.load_circuit(str(magna_path)).instructions
    lines = magna_path.read_text().splitlines()
    tick_before = [0] * (len(lines) + 1)
    c = 0
    for i, ln in enumerate(lines):
        tick_before[i + 1] = c + (ln.strip() == "TICK")
        c = tick_before[i + 1]
    lab, off = meta["step_labels"], meta["tick_offset"]
    out = {}
    for o in ops:
        src = str(ins[o].source)
        ln = int(src.rsplit(":", 2)[-2])
        t = tick_before[ln - 1]
        k = t - off
        out[o] = lab[k] if 0 <= k < len(lab) else ("input" if k < 0 else "tail")
    return out


def _zsum(z):
    t = z["total"]
    return dict(delta=t["delta"], delta_by_weight=t["delta_by_weight"], A0=z["A0"], rings=z["rings"],
                gate2=z.get("gate2"), gate3=z.get("gate3"))


_VERDICT = {"pass": False}          # read by __main__: exit status 1 when any gate failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--skip-acc", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--skip-w4", action="store_true")
    ap.add_argument("--cheap", action="store_true",
                    help="stop after the noise-model checks, the singles numbers and the check-segment brute gate")
    ap.add_argument("--opt", action="store_true", help="also run dZbar (dcheck_deltas/zbar123b.py) and weight 4")
    a = ap.parse_args()
    D = Path(a.out).resolve()
    circ, mg, res = D / "circ", D / "mg", D / "res"
    for x in (circ, mg, res, mg / "acc"):
        x.mkdir(parents=True, exist_ok=True)
    t2, t7 = "F30_r2", "F30_r7"
    S = dict(cand="F30", design="CATM3_Z", script=str(Path(__file__).resolve()), script_md5=md5(__file__),
             p=1e-3, p_init=3.356e-7, noise="uniform", seed_acc=11, shots_acc=1000000,
             tools=dict(gate=str(CM / "gate_brute.py"), w2=str(CM / "w2_drv.py"), w3=str(CM / "w3x_all.py"),
                        p0=str(CM / "p0.py"), noise=str(CM / "noise_audit.py"), chkop=str(CM / "mk_checkonly_acc.py"),
                        singles=str(HERE / "singles_f30.py"), acc=str(HERE / "acc_f30.py"),
                        zbar=str(DELTA / "zbar123b.py"), w4=str(DELTA / "w4x.py")),
             tool_md5={k: md5(v) for k, v in dict(gate=CM / "gate_brute.py", w2=CM / "w2_drv.py",
                                                  w3=CM / "w3x_all.py", p0=CM / "p0.py",
                                                  noise=CM / "noise_audit.py", chkop=CM / "mk_checkonly_acc.py",
                                                  singles=HERE / "singles_f30.py", acc=HERE / "acc_f30.py",
                                                  zbar=DELTA / "zbar123b.py", w4=DELTA / "w4x.py").items()
             if Path(v).exists()},            # the dcheck_deltas tools record only when that group is present
             stages={}, peaks_KB={}, gates={})
    ok = True

    def gate(name, cond, val):
        nonlocal ok
        S["gates"][name] = dict(pass_=bool(cond), value=val)
        ok &= bool(cond)
        return not cond and a.stop_on_fail

    def stage(name, cmd, outp: Path):
        log = res / f"{name}.log"
        if not Path(outp).exists():
            t0 = time.time()
            with open(log, "w") as fh:
                r = subprocess.run(TIME + [str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=str(D))
            if r.returncode != 0:
                raise RuntimeError(f"{name} failed ({r.returncode}), see {log}")
            S["stages"].setdefault("_seconds", {})[name] = round(time.time() - t0, 1)
        if log.exists():
            S["peaks_KB"][name] = peak_kb(log)

    try:
        # ---- r2 circuit: byte-comparison against the pinned reference ----
        stage(f"gen_{t2}", PY + [HERE / "gen_f.py", "--out", circ, "--rounds13", 2, "--tag", t2],
              circ / f"{t2}.meta.json")
        m2 = jl(circ / f"{t2}.meta.json")
        S["circuit"] = dict(num_steps=m2["params"]["num_steps"], check_steps=m2["params"]["check_steps"],
                            n_cat=m2["params"]["n_cat"], num_qubits=m2["num_qubits"],
                            num_detectors=m2["num_detectors"], n_flag_detectors=m2["params"]["n_flag_detectors"],
                            stim_deterministic=m2["stim_deterministic"], clifft_md5=m2["clifft_md5"],
                            stim_md5=m2["stim_md5"], sched_ok=m2["sched"]["ok"])
        if gate(f"md5_clifft_r2", md5(circ / f"{t2}.clifft.txt") == REF_MD5["r2"], m2["clifft_md5"]):
            return
        if gate("stim_deterministic_r2", m2["stim_deterministic"] is True, None):
            return
        if gate("sched_r2", m2["sched"]["ok"] is True, m2["sched"]["conflicts"]):
            return
        if gate("detectors_r2", m2["num_detectors"] == REF["n_detectors_r2"] and
                m2["num_qubits"] == REF["num_qubits"], [m2["num_detectors"], m2["num_qubits"]]):
            return
        base = mg / f"{t2}.base.magna"
        if not base.exists():
            sys.path.insert(0, str(REPO_ROOT / "magna_accel"))
            from to_magna import convert
            lines = [x for x in (circ / f"{t2}.clifft.txt").read_text().splitlines() if not x.startswith("E(")]
            base.write_text(convert("\n".join(lines) + "\n", list(range(m2["num_detectors"]))))
        p0 = res / "p0.json"
        stage("p0", PY + [CM / "p0.py", "--magna", base, "--nobs", NOBS, "--out", p0], p0)
        d0 = jl(p0)
        S["stages"]["p0"] = dict(acceptance=d0["acceptance"], error=d0["error"], note="p=0 as a control only")
        if gate("p0", d0["acceptance"] == 1.0 and d0["error"] == 0.0, [d0["acceptance"], d0["error"]]):
            return
        na = res / "noise_r2.json"
        stage("noise_r2", PY + [CM / "noise_audit.py", "--circ", circ / f"{t2}.clifft.txt", "--meta",
                                circ / f"{t2}.meta.json", "--out", na, "--table-out", res / "noise_r2_steps.json"], na)
        nz = jl(na)["summary"]
        S["stages"]["noise_r2"] = nz
        if gate("noise_r2", nz["n_violations"] == 0 and nz["rule5_deviations"] == 0,
                dict(violations=nz["n_violations"], r5=nz["rule5_deviations"])):
            return
        S["sched"] = {k: v for k, v in m2["sched"].items() if k != "steps"}
        chk = mg / f"{t2}_chkop.base.magna"
        stage("mk_chkop", PY + [CM / "mk_checkonly_acc.py", base, circ / f"{t2}.meta.json", chk, "--report",
                                res / "chkop_report.json"], chk)
        S["stages"]["chkop_filter"] = jl(res / "chkop_report.json")
        # ---- singles: the DEM-level numbers (n_singles, p_none, A0) on both segments ----
        for sec, mf_path in (("chk", chk), ("full", base)):
            sg = res / f"singles_{sec}.json"
            stage(f"singles_{sec}", PY + [HERE / "singles_f30.py", "--magna", mf_path, "--nobs", NOBS, "--out", sg], sg)
            sd = jl(sg)
            S["stages"][f"singles_{sec}"] = dict(n_singles=sd["n_singles"], p_none=sd["p_none"], A0=sd["A0_used"],
                                                 w1_malignant=sd["w1_n_malignant"], seconds=sd["seconds"])
            if gate(f"singles_{sec}",
                    sd["n_singles"] == REF[f"n_singles_{sec}"] and abs(sd["A0_used"] / REF[f"A0_{sec}"] - 1) < 1e-9
                    and sd["w1_n_malignant"] == 0,
                    dict(n_singles=sd["n_singles"], A0=sd["A0_used"], w1=sd["w1_n_malignant"])):
                return
        if a.cheap:
            # ---- r7 circuit byte-comparison + noise-model check, then stop ----
            stage(f"gen_{t7}", PY + [HERE / "gen_f.py", "--out", circ, "--rounds13", 7, "--tag", t7],
                  circ / f"{t7}.meta.json")
            m7 = jl(circ / f"{t7}.meta.json")
            S["circuit_r7_md5"] = m7["clifft_md5"]
            if gate("md5_clifft_r7", md5(circ / f"{t7}.clifft.txt") == REF_MD5["r7"], m7["clifft_md5"]):
                return
            if gate("stim_deterministic_r7", m7["stim_deterministic"] is True, None):
                return
            na7 = res / "noise_r7.json"
            stage("noise_r7", PY + [CM / "noise_audit.py", "--circ", circ / f"{t7}.clifft.txt", "--meta",
                                    circ / f"{t7}.meta.json", "--out", na7, "--table-out",
                                    res / "noise_r7_steps.json"], na7)
            nz7 = jl(na7)["summary"]
            S["stages"]["noise_r7"] = nz7
            gate("noise_r7", nz7["n_violations"] == 0 and nz7["rule5_deviations"] == 0,
                 dict(violations=nz7["n_violations"], r5=nz7["rule5_deviations"]))
            # the cheap brute gate on the check segment (1% of the class rows)
            g = res / "gate_chk.json"
            stage("gate_chk", PY + [CM / "gate_brute.py", "--magna", chk, "--nobs", NOBS, "--row-frac", 0.01,
                                    "--workers", a.workers, "--out", g], g)
            gd = jl(g)
            S["stages"]["gate_chk"] = dict(n_mismatch=gd["n_mismatch"], n_singles=gd["n_singles"],
                                           n_brute_pairs=gd["n_brute_pairs"])
            gate("gate_brute_chk", gd["gate_pass"], gd["n_mismatch"])
            return
        # ---- brute gate, weight 1/2 and weight 3 on both segments ----
        for sec, mf_path in (("chk", chk), ("full", base)):
            g = res / f"gate_{sec}.json"
            stage(f"gate_{sec}", PY + [CM / "gate_brute.py", "--magna", mf_path, "--nobs", NOBS, "--row-frac", 0.01,
                                       "--workers", a.workers, "--out", g], g)
            gd = jl(g)
            S["stages"][f"gate_{sec}"] = dict(n_mismatch=gd["n_mismatch"], n_singles=gd["n_singles"],
                                              n_brute_pairs=gd["n_brute_pairs"])
            if gate(f"gate_brute_{sec}", gd["gate_pass"], gd["n_mismatch"]):
                return
            w2 = res / f"w2_{sec}.json"
            stage(f"w2_{sec}", PY + [CM / "w2_drv.py", "--magna", mf_path, "--out", w2, "--workers", a.workers], w2)
            wd = jl(w2)
            S["stages"][f"w2_{sec}"] = dict(n_singles=wd["n_singles"], n_pairs=wd["n_pairs"], p_none=wd["p_none"],
                                            A0=wd["A0_used"], w1_malignant=wd["w1_n_malignant"],
                                            w2_malignant=wd["w2_n_malignant"],
                                            w2_accept_wrong_mass=wd["w2_accept_wrong_mass"], seconds=wd["seconds"])
            if gate(f"w12_{sec}", wd["w1_n_malignant"] == 0 and wd["w2_n_malignant"] == 0,
                    [wd["w1_n_malignant"], wd["w2_n_malignant"]]):
                return
            w3 = res / f"w3_{sec}.json"
            stage(f"w3_{sec}", PY + [CM / "w3x_all.py", "--magna", mf_path, "--nobs", NOBS, "--w2x", w2, "--A0",
                                     wd["A0_used"], "--workers", a.workers, "--out", w3], w3)
            d3 = jl(w3)
            hits = d3.get("hits") or []
            ops = {int(e.split(":")[0][2:]) for h in hits for e in h["example"] if e.startswith("op")}
            lab = step_of_ops(mf_path, m2, ops) if ops else {}
            hit_steps: dict = {}
            for h in hits:
                key = "+".join(sorted({lab[int(e.split(":")[0][2:])] if e.startswith("op") else e for e in h["example"]}))
                hit_steps[key] = hit_steps.get(key, 0) + h.get("n_triples", 1)
            S["stages"][f"w3_{sec}"] = dict(w3_malignant=d3["w3_n_malignant"], classes=d3["w3_n_malignant_class_triples"],
                                            accept_wrong_mass=d3["w3_accept_wrong_mass"], delta3_1mF=d3["w3_delta_1mF"],
                                            max_cand_hit=d3["max_cand_hit"], n_candidates=d3["n_candidates"],
                                            member_verify=d3.get("member_verify"), hit_steps=hit_steps)
            if sec == "chk":
                if gate("w3_chk", d3["w3_n_malignant"] == 0, d3["w3_n_malignant"]):
                    return
                if a.opt:
                    zc = res / "zbar123b_chk_r0.json"
                    stage("zbar123b_chk_r0", PY + [DELTA / "zbar123b.py", "--tag", "F30", "--clifft",
                                                   circ / f"{t2}.clifft.txt", "--meta", circ / f"{t2}.meta.json",
                                                   "--base", base, "--chk-base", chk, "--w2", w2, "--sec", "chk",
                                                   "--mgdir", mg, "--out", zc, "--rings", "0",
                                                   "--gate2-rings", "0", "--gate2-row-frac", 0.01,
                                                   "--gate3-rings", "0"], zc)
                    S["stages"]["zbar_chk_r0"] = _zsum(jl(zc))
                if a.screen:
                    return
            else:
                if gate("w3_full", d3["w3_n_malignant"] == REF["w3_full_malignant"], d3["w3_n_malignant"]):
                    return
        # ---- r7 circuit + noise-model check + retention ----
        if not a.skip_acc:
            stage(f"gen_{t7}", PY + [HERE / "gen_f.py", "--out", circ, "--rounds13", 7, "--tag", t7],
                  circ / f"{t7}.meta.json")
            m7 = jl(circ / f"{t7}.meta.json")
            S["circuit_r7_md5"] = m7["clifft_md5"]
            if gate("md5_clifft_r7", md5(circ / f"{t7}.clifft.txt") == REF_MD5["r7"], m7["clifft_md5"]):
                return
            if gate("stim_deterministic_r7", m7["stim_deterministic"] is True, None):
                return
            na7 = res / "noise_r7.json"
            stage("noise_r7", PY + [CM / "noise_audit.py", "--circ", circ / f"{t7}.clifft.txt", "--meta",
                                    circ / f"{t7}.meta.json", "--out", na7, "--table-out",
                                    res / "noise_r7_steps.json"], na7)
            nz7 = jl(na7)["summary"]
            S["stages"]["noise_r7"] = nz7
            if gate("noise_r7", nz7["n_violations"] == 0 and nz7["rule5_deviations"] == 0,
                    dict(violations=nz7["n_violations"], r5=nz7["rule5_deviations"])):
                return
            acc = res / "acc_r7.json"
            stage("acc_r7", PY + [HERE / "acc_f30.py", "--workdir", mg / "acc", "--post", "le1,le2,le3",
                                  "--shots", 1000000, "--seed", 11, "--out", acc], acc)
            S["stages"]["acc_r7"] = {r["post"]: dict(acceptance=r["estimates"]["acceptance"],
                                                     se=r["standard_errors"]["acceptance"],
                                                     cond_err=r["estimates"]["conditional_error"])
                                     for r in jl(acc)}
            for post, (ref_v, ref_se) in REF["acc_r7"].items():
                got = S["stages"]["acc_r7"][post]
                if gate(f"acc_r7_{post}", abs(got["acceptance"] - ref_v) <= 4 * ref_se,
                        dict(got=got["acceptance"], ref=ref_v, ref_se=ref_se)):
                    return
        if not a.opt:
            return
        # ---- optional: dZbar (full circuit, 10 rings) and weight 4 (check segment / full circuit) ----
        zf = res / "zbar123b_full.json"
        stage("zbar123b_full", PY + [DELTA / "zbar123b.py", "--tag", "F30", "--clifft", circ / f"{t2}.clifft.txt",
                                     "--meta", circ / f"{t2}.meta.json", "--base", base, "--w2",
                                     res / "w2_full.json", "--sec", "full", "--mgdir", mg, "--out", zf,
                                     "--gate2-rings", "0", "--gate2-row-frac", 0.002, "--gate3-rings", "0"], zf)
        S["stages"]["zbar_full"] = _zsum(jl(zf))
        if gate("zbar_w1", S["stages"]["zbar_full"]["delta_by_weight"]["w1"] == 0,
                S["stages"]["zbar_full"]["delta_by_weight"]["w1"]):
            return
        if not a.skip_w4:
            for sec, mf_path, nb in (("chk", chk, 0), ("full", base, 4)):
                w2, w3, w4 = res / f"w2_{sec}.json", res / f"w3_{sec}.json", res / f"w4_{sec}.json"
                stage(f"w4_{sec}", PY + [DELTA / "w4x.py", "--magna", mf_path, "--nobs", NOBS, "--w2x", w2, "--w3x",
                                         w3, "--A0", jl(w2)["A0_used"], "--buckets", nb, "--workers", 1,
                                         "--out", w4], w4)
                d4 = jl(w4)
                S["stages"][f"w4_{sec}"] = dict(E4=d4["E4"], delta4=d4["delta4"], n_malignant=d4["w4_n_malignant"],
                                                A0=d4["A0"], p_none=d4["p_none"], t=d4["t_total"])
                if sec == "full":
                    if gate("w4_full", d4["w4_n_malignant"] == REF["w4_full_malignant"]
                            and abs(d4["delta4"] / REF["delta4_full"] - 1) < 0.02,
                            dict(n=d4["w4_n_malignant"], delta4=d4["delta4"])):
                        return
                    # weight <= 3 malignant 0 (gate w3_full) and weight 4 malignant nonzero:
                    S["magic_distance"] = 4
    except Exception as e:  # noqa: BLE001
        ok = False
        S.setdefault("fail", []).append(f"exception: {e!r}"[:500])
        raise
    finally:
        S["pass"] = ok
        _VERDICT["pass"] = ok
        sp = D / "summary.json"
        if sp.exists():
            sp = D / f"summary_{time.strftime('%Y%m%dT%H%M%S')}.json"
        sp.write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str))
        print(json.dumps(dict(cand="F30", pass_=ok, fail=S.get("fail"), gates={k: v["pass_"] for k, v in S["gates"].items()},
                             circuit=S.get("circuit"), magic_distance=S.get("magic_distance")), ensure_ascii=False))


if __name__ == "__main__":
    main()
    sys.exit(0 if _VERDICT["pass"] else 1)
