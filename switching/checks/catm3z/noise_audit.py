# Step-by-step, qubit-by-qubit noise audit (rules R1-R6) reading only the circuit text, never going
# through Timeline; driven as a subprocess by catm3z_verify.py.
"""Item 3: step-by-step, qubit-by-qubit noise audit (README "noise and scheduling conventions",
rules 1-6), reading only the circuit text, never going through Timeline.

    python -I noise_audit.py --circ circ/CATM3_Z_r7.clifft.txt --meta circ/CATM3_Z_r7.meta.json \
        --out out/noise_r7.json [--table-out out/noise_r7_steps.json]

(catm3z_verify.py writes the circuit and meta files with circuits.py and calls this script the same way.)

Step-by-step checks (each step = between two TICKs; block 0 = input block, last block = after the
final step):
  R1  at most one operation per qubit per step; live qubits (reset/encoded and not yet measured)
      carry exactly DEP1(p) on steps where they have no operation, dead qubits must carry no noise;
      non-reset operations act only on live qubits; resets act only on dead qubits (no live state
      discarded).
  R2  gate noise types and probabilities: X_ERROR(p) after R, Z_ERROR(p) after RX, X_ERROR(p)
      before M, Z_ERROR(p) before MX, DEPOLARIZE2(p) after CX (pairwise), DEPOLARIZE1(p) after
      single-qubit gates (T/T_DAG/S/S_DAG); pre-measurement noise lines come before all operation
      lines, post-gate noise and idles after.
  R3  no MR/MRX within a step (measurements and resets not merged).
  R4  no H within a step.
  R5  (recorded, not a violation) per check-auxiliary qubit: deviations from reset step = first-use
      step - 1 and measurement step = last-use step + 1, with the idle step counts.
  R6  noiseless zones: the input block allows only encoding gates, TPP, E(p_init); noiseless zones
      between steps allow only classical controlled Paulis and annotations; after the final step
      only MPP/readout, no noise.
Expected and actual noise are compared as multisets per step keyed by (channel, qubit/qubit pair),
any difference recorded as a violation (uniform model; a single noise probability p everywhere).
CLI --noise defaults to meta["params"]["noise"] (absent key = uniform).
Also emits: the full channel-to-operation mapping table, and per-step details of the window steps
(BC7 layer-8 CX step, BC7 measurement step, the check body, BC13 round-1 reset step).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

try:
    import resource
except ImportError:               # no resource module on Windows
    resource = None

# ---- parsing helpers ----
NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "E", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2",
         "ELSE_CORRELATED_ERROR", "HERALDED_ERASE"}
ANNOT = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
MEAS = {"M": "Z", "MX": "X", "MZ": "Z"}
RESET = {"R": "Z", "RX": "X", "RZ": "Z"}
GATE1 = {"T", "T_DAG", "S", "S_DAG", "H", "X", "Y", "Z", "SQRT_X", "SQRT_X_DAG"}
GATE2 = {"CX", "CZ", "CNOT"}


def md5_file(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def md5_text(t: str) -> str:
    return hashlib.md5(t.encode()).hexdigest()


def write_new(path, obj) -> None:
    """Refuses to overwrite; obj written directly if str, else as json."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        path.write_text(obj)
    else:
        path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


_NAME = re.compile(r"^([A-Z_0-9]+)(\(([^)]*)\))?\s*(.*)$")


def parse_line(line: str):
    m = _NAME.match(line.strip())
    if not m:
        raise ValueError(line)
    name, _, arg, rest = m.groups()
    if arg in (None, ""):
        val = None
    else:
        try:
            val = float(arg)
        except ValueError:
            val = arg                       # coordinates as in DETECTOR(1, 0, 0)
    return name, val, rest.split()


def n_records(name: str, targets: list) -> int:
    if name in MEAS or name in ("MY", "MR", "MRX", "MRY"):
        return len(targets)
    if name == "MPP":
        return len(targets)
    return 0


class Line:
    __slots__ = ("raw", "name", "arg", "targets", "kind", "rec0")

    def __init__(self, raw, name, arg, targets, kind, rec0):
        self.raw, self.name, self.arg, self.targets, self.kind, self.rec0 = raw, name, arg, targets, kind, rec0


def classify(name: str, targets: list) -> str:
    if name in ANNOT:
        return "annot"
    if any(t.startswith("rec[") for t in targets):
        return "feedback"
    if name in NOISE:
        return "noise"
    return "op"


def parse_chunks(text: str):
    """Returns chunks (one list of Line per block). Line.rec0 = number of measurement records
    emitted before this line (absolute numbering origin)."""
    chunks = [[]]
    nrec = 0
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if raw.strip() == "TICK":
            chunks.append([])
            continue
        name, arg, targets = parse_line(raw)
        kind = classify(name, targets)
        chunks[-1].append(Line(raw, name, arg, targets, kind, nrec))
        nrec += n_records(name, targets) if kind == "op" else 0
    return chunks


def qubits_of(targets) -> list[int]:
    out = []
    for t in targets:
        if t.startswith("rec["):
            continue
        if "*" in t or t[0] in "XYZ!":
            for f in t.split("*"):
                f = f.lstrip("!")
                out.append(int(f[1:]))
        else:
            out.append(int(t))
    return out


def rec_abs(line: Line, t: str) -> int:
    k = int(t[4:-1])
    return line.rec0 + k


def step_chunks(text: str, labels: list[str], tick_offset: int = 1):
    """[(label, [Line...])], block 0 being the input block (label 'input'), the last block 'after'."""
    ch = parse_chunks(text)
    assert len(ch) == len(labels) + tick_offset + 1, (len(ch), len(labels))
    out = [("input", ch[0])]
    for i in range(1, tick_offset):
        out.append((f"extra{i}", ch[i]))
    for lab, c in zip(labels, ch[tick_offset:tick_offset + len(labels)]):
        out.append((lab, c))
    out.append(("after", ch[-1]))
    return out

# ---- end parsing helpers ----

PRE = {"M": "X_ERROR", "MX": "Z_ERROR"}
POST = {"R": "X_ERROR", "RX": "Z_ERROR"}
G1 = {"T", "T_DAG", "S", "S_DAG"}
INPUT_OK = {"H", "CX", "TPP", "SPP", "E", "R", "RX"}
AFTER_OK = {"MPP", "TPP", "TPP_DAG", "SPP", "SPP_DAG", "DETECTOR", "OBSERVABLE_INCLUDE", "H", "CX", "M", "MX", "S", "S_DAG",
            "QUBIT_COORDS", "SHIFT_COORDS"}


NOISES = ("uniform",)


def audit(text: str, meta: dict, p: float, noise: str = "uniform"):
    if noise not in NOISES:
        raise ValueError(f"noise must be one of {NOISES}")

    def K(chan, prob, tgt):                 # uniform key carries no probability
        return (chan, tgt)
    labels = meta["step_labels"]
    roles = {int(k): v for k, v in meta["roles"].items()}
    chunks = step_chunks(text, labels, meta.get("tick_offset", 1))
    viol = []
    live: set = set()
    # block 0: input (noiseless encoding + E(p_init))
    lab0, lines0 = chunks[0]
    for ln in lines0:
        if ln.name not in INPUT_OK:
            viol.append(dict(step="input", rule="R6", msg=f"noise block appears at input: {ln.name}"))
        if ln.name == "E":
            if ln.arg != meta["params"]["p_init"]:
                viol.append(dict(step="input", rule="R6", msg=f"E probability {ln.arg} != p_init"))
            continue
        live |= set(qubits_of(ln.targets))
    p_init_lines = sum(ln.name == "E" for ln in lines0)
    table = []
    life: dict = {}                         # qubit -> [(step index, activity)]
    idle_count = Counter()
    chan_map = Counter()
    for si, (lab, lines) in enumerate(chunks[1:-1]):
        # noiseless zone (before this step): controlled Paulis, annotations
        k = 0
        while k < len(lines) and lines[k].kind in ("feedback", "annot"):
            k += 1
        body = lines[k:]
        for ln in body:
            if ln.kind in ("feedback", "annot"):
                viol.append(dict(step=lab, rule="R6", msg=f"noiseless segment inside step: {ln.raw[:60]}"))
        op_idx = [i for i, ln in enumerate(body) if ln.kind == "op"]
        if not op_idx:
            ops, pre, post = [], [], [ln for ln in body if ln.kind == "noise"]
        else:
            a, b = op_idx[0], op_idx[-1]
            ops = body[a:b + 1]
            pre = body[:a]
            post = body[b + 1:]
            if any(ln.kind != "op" for ln in ops):
                viol.append(dict(step=lab, rule="R2", msg="noise line between operation lines"))
                ops = [ln for ln in ops if ln.kind == "op"]
        touched = Counter()
        exp_pre, exp_post = Counter(), Counter()
        acts = {}
        new_live, gone = set(), set()
        for ln in ops:
            name = ln.name
            qs = qubits_of(ln.targets)
            if name in ("MR", "MRX", "MRY"):
                viol.append(dict(step=lab, rule="R3", msg=f"{name} merges measurement and reset"))
            if name == "H":
                viol.append(dict(step=lab, rule="R4", msg="H inside step"))
            for q in qs:
                touched[q] += 1
            if name in POST:
                for q in qs:
                    if q in live:
                        viol.append(dict(step=lab, rule="R1", msg=f"reset touches inactive qubit {q}"))
                    exp_post[K(POST[name], p, q)] += 1
                    acts[q] = name
                    new_live.add(q)
            elif name in PRE:
                for q in qs:
                    if q not in live:
                        viol.append(dict(step=lab, rule="R1", msg=f"measurement on inactive qubit {q}"))
                    exp_pre[K(PRE[name], p, q)] += 1
                    acts[q] = name
                    gone.add(q)
            elif name == "CX":
                for c, t in zip(qs[0::2], qs[1::2]):
                    for q in (c, t):
                        if q not in live:
                            viol.append(dict(step=lab, rule="R1", msg=f"CX acts on inactive qubit {q}"))
                    exp_post[K("DEPOLARIZE2", p, (c, t))] += 1
                    acts[c] = f"CX>{t}"
                    acts[t] = f"CX<{c}"
            elif name in G1:
                for q in qs:
                    if q not in live:
                        viol.append(dict(step=lab, rule="R1", msg=f"{name} acts on inactive qubit {q}"))
                    exp_post[K("DEPOLARIZE1", p, q)] += 1
                    acts[q] = name
            else:
                viol.append(dict(step=lab, rule="R2", msg=f"unexpected intra-step operation {name}"))
        for q, c in touched.items():
            if c > 1:
                viol.append(dict(step=lab, rule="R1", msg=f"qubit {q} operated {c} times in this step"))
        idle = sorted(live - set(touched))
        for q in idle:
            exp_post[("DEPOLARIZE1", q)] += 1
            acts[q] = "idle"
            idle_count[q] += 1
        # actual noise
        got_pre, got_post = Counter(), Counter()
        for which, lst in (("pre", pre), ("post", post)):
            for ln in lst:
                if ln.kind != "noise":
                    viol.append(dict(step=lab, rule="R6", msg=f"non-noise line {ln.raw[:50]}"))
                    continue
                if ln.arg != p:
                    viol.append(dict(step=lab, rule="R2", msg=f"{ln.name} probability {ln.arg} != p"))
                qs = qubits_of(ln.targets)
                tgt = got_pre if which == "pre" else got_post
                if ln.name == "DEPOLARIZE2":
                    for c, t in zip(qs[0::2], qs[1::2]):
                        tgt[K(ln.name, ln.arg, (c, t))] += 1
                else:
                    for q in qs:
                        tgt[K(ln.name, ln.arg, q)] += 1
        for nm, e, g in (("pre", exp_pre, got_pre), ("post", exp_post, got_post)):
            if e != g:
                miss = list((e - g).elements())[:10]
                extra = list((g - e).elements())[:10]
                viol.append(dict(step=lab, rule="R1/R2", msg=f"{nm} noise mismatch", missing=miss, extra=extra,
                                 n_missing=sum((e - g).values()), n_extra=sum((g - e).values())))
        # channel mapping
        for ln in ops:
            chan_map[(ln.name, PRE.get(ln.name) or POST.get(ln.name) or
                      ("DEPOLARIZE2" if ln.name == "CX" else "DEPOLARIZE1" if ln.name in G1 else "?"))] += 1
        for q, act in acts.items():
            life.setdefault(q, []).append((si, act))
        table.append(dict(step=si, label=lab, live_start=len(live), n_touched=len(touched), n_idle=len(idle),
                          ops={nm: sorted(q for q, a_ in acts.items() if a_ == nm or a_.startswith(nm + ">"))
                               for nm in ("R", "RX", "M", "MX", "T", "T_DAG", "S", "S_DAG")
                               if any(a_ == nm for a_ in acts.values())},
                          cx=sorted((q, int(a_[3:])) for q, a_ in acts.items() if a_.startswith("CX>")),
                          idle=idle))
        live = (live | new_live) - gone
    # after the final step
    for ln in chunks[-1][1]:
        if ln.kind == "noise":
            viol.append(dict(step="after", rule="R6", msg=f"noise after final step: {ln.name}"))
        elif ln.kind == "op" and ln.name not in AFTER_OK:
            viol.append(dict(step="after", rule="R6", msg=f"token after final step: {ln.name}"))
    # R5: check auxiliaries reset right before use and measured right after
    chk = sorted(q for q, r in roles.items() if r.startswith("acc") or r in ("zflag", "r1", "r2", "chk"))
    r5 = []
    per_chk = {}
    for q in chk:
        ev = life.get(q, [])
        busy = [(s, a_) for s, a_ in ev if a_ != "idle"]
        if not busy:
            continue
        res = [s for s, a_ in busy if a_ in ("R", "RX")]
        mea = [s for s, a_ in busy if a_ in ("M", "MX")]
        use = [s for s, a_ in busy if a_ not in ("R", "RX", "M", "MX")]
        rec = dict(reset=res, meas=mea, first_use=min(use) if use else None, last_use=max(use) if use else None,
                   idle=idle_count[q])
        per_chk[q] = rec
        if use and (len(res) != 1 or res[0] != rec["first_use"] - 1 or len(mea) != 1 or mea[0] != rec["last_use"] + 1):
            r5.append(dict(q=q, role=roles.get(q), labels=dict(reset=[labels[s] for s in res], meas=[labels[s] for s in mea],
                                                              first_use=labels[rec["first_use"]],
                                                              last_use=labels[rec["last_use"]]), idle=idle_count[q]))
    # idle totals by role (window steps only, and over the whole circuit)
    def role_class(r):
        if r.startswith("d7:"):
            return "data7"
        if r.startswith("acc") or r in ("r1", "r2", "chk"):
            return "check_acc_or_partner"
        if r == "zflag":
            return "zflag"
        return r
    win = [i for i, t in enumerate(table) if t["label"].startswith("check:") or t["label"] in ("bc7:cx8", "bc7:meas", "bc13r1:reset")]
    idle_by_role_window = Counter()
    for i in win:
        for q in table[i]["idle"]:
            idle_by_role_window[role_class(roles.get(q, "other"))] += 1
    window_detail = [dict(label=table[i]["label"], live_start=table[i]["live_start"], n_touched=table[i]["n_touched"],
                          n_idle=table[i]["n_idle"],
                          ops={k: len(v) for k, v in table[i]["ops"].items()}, n_cx=len(table[i]["cx"]),
                          check_ops=dict(
                              R=[q for q in table[i]["ops"].get("R", []) if q in set(chk)],
                              RX=[q for q in table[i]["ops"].get("RX", []) if q in set(chk)],
                              n_cx_touching_check=sum(c in set(chk) or t in set(chk) for c, t in table[i]["cx"]),
                              n_idle_check=sum(q in set(chk) for q in table[i]["idle"])))
                     for i in win]
    summary = dict(n_steps=len(table), n_violations=len(viol), p_init_lines=p_init_lines,
                   rule5_deviations=len(r5), idle_by_role_window=dict(idle_by_role_window),
                   total_idle_window=sum(idle_by_role_window.values()),
                   chan_map={f"{a}->{b}": c for (a, b), c in sorted(chan_map.items())},
                   check_qubits=len(per_chk), check_idle_total=sum(v["idle"] for v in per_chk.values()),
                   check_idle_max=max((v["idle"] for v in per_chk.values()), default=0))
    return summary, viol, r5, table, window_detail, per_chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circ", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table-out", default=None)
    ap.add_argument("--p", type=float, default=1e-3)
    ap.add_argument("--noise", choices=NOISES, default=None, help="defaults to meta params.noise (absent key = uniform)")
    a = ap.parse_args()
    for f in [a.out] + ([a.table_out] if a.table_out else []):
        assert not Path(f).exists(), f"refusing to overwrite {f}"
    t0 = time.time()
    text = Path(a.circ).read_text()
    meta = json.loads(Path(a.meta).read_text())
    noise = a.noise or meta.get("params", {}).get("noise", "uniform")
    summary, viol, r5, table, wd, per_chk = audit(text, meta, a.p, noise)
    res = dict(script=str(Path(__file__).resolve()), script_md5=md5_file(__file__),
               circ=str(Path(a.circ).resolve()), circ_md5=md5_file(a.circ), meta=str(Path(a.meta).resolve()),
               p=a.p, summary=summary, violations=viol, rule5_deviations=r5, window_steps=wd,
               peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None,
               seconds=round(time.time() - t0, 1))
    write_new(a.out, res)
    if a.table_out:
        write_new(a.table_out, dict(circ_md5=res["circ_md5"], script=res["script"], steps=table,
                                    check_qubits={str(k): v for k, v in per_chk.items()}))
    print(Path(a.circ).name, "violations", len(viol), "r5_dev", len(r5), "idle_window", summary["total_idle_window"],
          "peak MB", round(res["peak_rss_MB"]) if res["peak_rss_MB"] is not None else "n/a")


if __name__ == "__main__":
    main()
