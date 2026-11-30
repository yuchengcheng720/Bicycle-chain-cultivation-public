"""Acceptance driver for a placement-aware cat-state tree (geo_tree): a copy of
switching/checks/catm3z_verify.py with these changes only (the md5 of the original is recorded in
summary.source_md5):
  1. the circuit generation (circuits.py), the protocol proof (proof.py) and the retention
     (catm3z_le3.py) run in a patched process through run_tree.py;
  2. with --spec ref the circuit md5s are gated against the reference; other specs only record them;
  3. a final le3 stage (7 rounds, 1e6 shots, seed 11);
  4. --full: the weight-1..3 stages also on the full circuit; for spec != ref the w3_full gate only
     requires the malignant count and their steps to equal the reference (70, all in bc7:cx2),
     Delta_3 is recorded, not compared (A0 changes with the idling).

    python -I -B verify_tree.py --out <dir> --spec <spec> [--full]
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
REPO_ROOT = HERE.parents[2]
SW = REPO_ROOT / "switching"
CM = SW / "checks" / "catm3z"
SRC = SW / "checks" / "catm3z_verify.py"
MA = REPO_ROOT / "magna_accel"
PY = [sys.executable, "-I", "-B"]
TIME = ["/usr/bin/time", "-f", "peak_%MKB_%es"] if Path("/usr/bin/time").exists() else []
NOBS = 10
# reference circuit md5s (the current CATM3_Z circuits; ../dcheck_deltas pins the same rounds13 = 2 clifft)
REF_MD5 = {("clifft", 2): "130bdc1c2cc0b9d23eb6c4a725280d9b", ("clifft", 7): "bc989b1759ac4dce598f1e5042eb85f1",
           ("stim", 2): "a12d5d44ed7e21fa6fa76abd3d1f8500", ("stim", 7): "508b1248057b66aee2fdd306fdb4cca0"}
# reference acceptance numbers (../dcheck_deltas/out/CATM3_Z/summary.json)
REF = dict(w3_full_malignant=70, w3_full_delta3=9.771619e-12, w3_full_steps={"bc7:cx2": 70})


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def jl(p: Path):
    return json.loads(Path(p).read_text())


def peak_kb(log: Path):
    for ln in reversed(log.read_text().splitlines()):
        if ln.startswith("peak_"):
            return int(ln.split("_")[1][:-2])
    return None


def step_of_ops(magna_path: Path, meta: dict, ops: set) -> dict:
    """magna instruction index -> step label."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--noise", choices=("uniform", "atom"), default="uniform")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    atom = a.noise == "atom"
    PYP = PY + [HERE / "run_tree.py", a.spec]
    D = Path(a.out).resolve()
    circ, mg, res = D / "circ", D / "mg", D / "res"
    for x in (circ, mg, res):
        x.mkdir(parents=True, exist_ok=True)
    S = dict(script=Path(__file__).name, script_md5=md5(__file__), p=1e-3, noise=a.noise,
             tool_md5={f.name: md5(f) for f in sorted(CM.glob("*.py"))}, spec=a.spec, source_md5=md5(SRC),
             geo_tree_md5=md5(HERE / "geo_tree.py"), stages={}, peaks_KB={}, gates={})
    ok = True

    def gate(name, cond, val):
        nonlocal ok
        S["gates"][name] = dict(pass_=bool(cond), value=val)
        ok &= bool(cond)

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
        for r13 in (2, 7):
            t = f"CATM3_Z_r{r13}"
            stage(f"gen_{t}", PYP + [CM / "circuits.py", "--out", circ, "--rounds13", r13, "--tag", t]
                  + (["--noise", "atom"] if atom else []), circ / f"{t}.meta.json")
            for v in ("clifft", "stim"):
                if atom:
                    S.setdefault("atom_md5", {})[f"{v}_r{r13}"] = md5(circ / f"{t}.{v}.txt")
                elif a.spec != "ref":
                    S.setdefault("md5", {})[f"{v}_r{r13}"] = md5(circ / f"{t}.{v}.txt")
                else:
                    gate(f"md5_{v}_r{r13}", md5(circ / f"{t}.{v}.txt") == REF_MD5[(v, r13)], md5(circ / f"{t}.{v}.txt"))
            if atom:
                gate(f"meta_noise_r{r13}", jl(circ / f"{t}.meta.json")["params"].get("noise") == "atom", None)
            gate(f"stim_deterministic_r{r13}", jl(circ / f"{t}.meta.json")["stim_deterministic"] is True, None)
            na = res / f"noise_r{r13}.json"
            stage(f"noise_r{r13}", PY + [CM / "noise_audit.py", "--circ", circ / f"{t}.clifft.txt", "--meta",
                                         circ / f"{t}.meta.json", "--out", na], na)
            sm = jl(na)["summary"]
            S["stages"][f"noise_r{r13}"] = sm
            gate(f"noise_r{r13}", sm["n_violations"] == 0 and sm["rule5_deviations"] == 0,
                 dict(violations=sm["n_violations"], r5=sm["rule5_deviations"]))
        t2 = "CATM3_Z_r2"
        m2 = jl(circ / f"{t2}.meta.json")
        S["circuit"] = dict(num_steps=m2["params"]["num_steps"], check_steps=m2["params"]["check_steps"],
                            n_cat=m2["params"]["n_cat"], num_qubits=m2["num_qubits"], num_detectors=m2["num_detectors"],
                            clifft_md5=m2["clifft_md5"], stim_md5=m2["stim_md5"], cat_ops_t=m2["params"]["cat_ops_t"])
        pf = res / "proof.json"
        stage("proof", PYP + [CM / "proof.py", "--out", pf], pf)
        pr = jl(pf)
        S["stages"]["proof"] = {k: pr[k] for k in ("n_order_violations", "n_gf2_bad", "root_data_X_weight", "B_tableau", "pass_")}
        gate("proof", pr["pass_"] and pr["B_tableau"]["ok"] == 200, pr["B_tableau"])
        base = mg / f"{t2}.base.magna"
        if not base.exists():
            sys.path.insert(0, str(MA))
            from to_magna import convert
            lines = [x for x in (circ / f"{t2}.clifft.txt").read_text().splitlines() if not x.startswith("E(")]
            base.write_text(convert("\n".join(lines) + "\n", list(range(m2["num_detectors"]))))
        p0 = res / "p0.json"
        stage("p0", PY + [CM / "p0.py", "--magna", base, "--nobs", NOBS, "--out", p0], p0)
        d0 = jl(p0)
        S["stages"]["p0"] = dict(acceptance=d0["acceptance"], error=d0["error"], note="p=0 is a control only")
        gate("p0", d0["acceptance"] == 1.0 and d0["error"] == 0.0, [d0["acceptance"], d0["error"]])
        chk = mg / f"{t2}_chkop.base.magna"
        stage("mk_chkop", PY + [CM / "mk_checkonly_acc.py", base, circ / f"{t2}.meta.json", chk, "--report",
                                res / "chkop_report.json"], chk)
        S["stages"]["chkop_filter"] = jl(res / "chkop_report.json")
        secs = [("chk", chk)] + ([("full", base)] if a.full else [])
        for sec, mf in secs:
            g = res / f"gate_{sec}.json"
            stage(f"gate_{sec}", PY + [CM / "gate_brute.py", "--magna", mf, "--nobs", NOBS, "--row-frac", 0.01, "--workers",
                                       a.workers, "--out", g], g)
            gd = jl(g)
            S["stages"][f"gate_{sec}"] = dict(n_mismatch=gd["n_mismatch"], n_singles=gd["n_singles"],
                                              n_brute_pairs=gd["n_brute_pairs"])
            gate(f"gate_brute_{sec}", gd["gate_pass"], gd["n_mismatch"])
            w2 = res / f"w2_{sec}.json"
            stage(f"w2_{sec}", PY + [CM / "w2_drv.py", "--magna", mf, "--out", w2, "--workers", a.workers], w2)
            wd = jl(w2)
            S["stages"][f"w2_{sec}"] = dict(n_singles=wd["n_singles"], n_pairs=wd["n_pairs"], p_none=wd["p_none"],
                                            A0=wd["A0_used"], w1_malignant=wd["w1_n_malignant"],
                                            w2_malignant=wd["w2_n_malignant"],
                                            w2_accept_wrong_mass=wd["w2_accept_wrong_mass"], seconds=wd["seconds"])
            gate(f"w12_{sec}", wd["w1_n_malignant"] == 0 and wd["w2_n_malignant"] == 0,
                 [wd["w1_n_malignant"], wd["w2_n_malignant"]])
            w3 = res / f"w3_{sec}.json"
            stage(f"w3_{sec}", PY + [CM / "w3x_all.py", "--magna", mf, "--nobs", NOBS, "--w2x", w2, "--A0", wd["A0_used"],
                                     "--workers", a.workers, "--out", w3], w3)
            d3 = jl(w3)
            hits = d3.get("hits") or []
            ops = {int(e.split(":")[0][2:]) for h in hits for e in h["example"] if e.startswith("op")}
            lab = step_of_ops(mf, m2, ops) if ops else {}
            hit_steps: dict = {}
            for h in hits:
                key = "+".join(sorted({lab[int(e.split(":")[0][2:])] if e.startswith("op") else e for e in h["example"]}))
                hit_steps[key] = hit_steps.get(key, 0) + h.get("n_triples", 1)
            S["stages"][f"w3_{sec}"] = dict(w3_malignant=d3["w3_n_malignant"], classes=d3["w3_n_malignant_class_triples"],
                                            accept_wrong_mass=d3["w3_accept_wrong_mass"], delta3_1mF=d3["w3_delta_1mF"],
                                            max_cand_hit=d3["max_cand_hit"], n_candidates=d3["n_candidates"],
                                            hit_steps=hit_steps)
            if sec == "chk":
                gate("w3_chk", d3["w3_n_malignant"] == 0, d3["w3_n_malignant"])
            elif atom:
                gate("w3_full", d3["w3_n_malignant"] <= REF["w3_full_malignant"]
                     and set(hit_steps) <= set(REF["w3_full_steps"]),
                     dict(n=d3["w3_n_malignant"], delta3=d3["w3_delta_1mF"], steps=hit_steps,
                          uniform_ref=dict(n=REF["w3_full_malignant"], delta3=REF["w3_full_delta3"])))
            elif a.spec != "ref":
                gate("w3_full", d3["w3_n_malignant"] == REF["w3_full_malignant"] and hit_steps == REF["w3_full_steps"],
                     dict(n=d3["w3_n_malignant"], delta3=d3["w3_delta_1mF"], steps=hit_steps,
                          ref=dict(n=REF["w3_full_malignant"], delta3=REF["w3_full_delta3"])))
            else:
                gate("w3_full", d3["w3_n_malignant"] == REF["w3_full_malignant"] and hit_steps == REF["w3_full_steps"]
                     and abs(d3["w3_delta_1mF"] / REF["w3_full_delta3"] - 1) < 1e-3,
                     dict(n=d3["w3_n_malignant"], delta3=d3["w3_delta_1mF"], steps=hit_steps))
        le = res / "le3.json"
        stage("le3", PYP + [SW / "checks" / "catm3z_le3.py", "--shots", a.shots, "--seed", 11, "--rounds13", 7,
                            "--out", le], le)
        S["stages"]["le3"] = jl(le)
    except Exception as e:  # noqa: BLE001
        ok = False
        S.setdefault("fail", []).append(f"exception: {e!r}"[:500])
        raise
    finally:
        S["pass"] = ok
        sp = D / "summary.json"
        if sp.exists():
            sp = D / f"summary_{time.strftime('%Y%m%dT%H%M%S')}.json"
        sp.write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str))
        print(json.dumps(dict(pass_=ok, gates={k: v["pass_"] for k, v in S["gates"].items()}, summary=sp.name),
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
