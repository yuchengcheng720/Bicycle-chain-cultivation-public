# -*- coding: utf-8 -*-
"""Entry point for stage-1 (Steane d=3 injection + cultivation) formal batches: exact-T sampling
with clifft -> full postselection -> keep / kept_err (= downstream p_init).

  python run_formal.py --shots 10000000000 --seed <new seed>             # defaults are the formal configuration, see below
  python run_formal.py --shots ... --seed ... --workers 8                # multiprocess (one clifft thread per worker)
  python run_formal.py --resume <run_dir>                                # resume (skip chunks already on disk; verify each)
  python run_formal.py --summarize <run_dir>                             # summarize only (unfinished runs are marked partial)

Defaults = the formal configuration: unitary injection, check=zflag (Chan 2609.17706 fig. 8 Z flag),
schedule=compact (rule-5 rescheduling, circuit_schedule.py), exact-T mode,
p=1e-3, uniform noise, full postselection. Noise on compact circuits is written directly on the step
table following rules 1-6 of switching/README.md (dispatched automatically by
injection_circuit.make_noisy_circuit); the manifest's "noise_writing" records the writing and
circuit_info.noise_audit the per-step audit (noise_audit.py) violation counts (compact must be all
zeros).

--mode Y: the formal entry point for the stage-1 |Y⟩ variant. Defaults check=double (Gidney, no
flags) and schedule=compact (these two defaults apply only in the Y branch; the global
DEFAULT_CHECK=zflag and T-mode behavior are unchanged); only compact is supported. The circuit is
the S-version compact circuit passed through circuit_schedule.y_target_compact: S<->S_DAG swapped in
the body (output Ȳ=+1, the |Y⟩ input sign convention of switching/routes/route2_y.py) plus the tail-boundary Y^⊗7 group reading
−Y^⊗7=Ȳ (clifft judges obs by absolute parity, so this change is mandatory); the noise placement is
item-by-item identical to the S version. No T rewrite; the clifft sampling path is the same as for T
(clifft is also exact for Clifford circuits). obs reads Ȳ; kept_err is the Y-variant p_init.
--mode S runs the S surrogate (output Ȳ=−1).

Output directories (T/Y symmetric): new batches default out-root = this module's results/<mode>/
(one subdirectory per mode T/Y/S); --resume / --summarize take explicit paths.

Run layout and conventions:
  - run directory <out-root>/<run_id>/, default out-root = this module's results/<mode>/; an
    existing run_id is rejected (exit code 2; use --resume to continue);
  - manifest.json is written as soon as the run starts (params, seed and its derivation rule, code
    sha256 (this module's entry point and circuit code + all files under _vendor/), three circuit
    sha256s, and the environment: python/numpy/stim/clifft versions + system/architecture/platform/
    host/CPU); a missing clifft version is an error;
  - circuit files (CRLF line endings): cult_noiseless.stim, cult_noisy.stim, cult_input.clifft.txt;
  - chunks/chunk_<i>.json: per-chunk counts (atomic write: .tmp first, then os.replace);
    timing.jsonl (per chunk shots, wall clock, CPU seconds); run.log; summary.json; _COMPLETE is
    written last (only after all chunks are on disk);
  - --resume: the explicitly given CLI params vs manifest params, current code sha256 vs manifest,
    the current three circuit sha256s vs manifest, and the environment
    (python/numpy/stim/clifft/system/architecture) are compared item by item; any mismatch aborts
    with the differences printed, exit code 2; if _COMPLETE exists, nothing is done.

Chunking and seeds (deterministic definition): chunk i samples n_i = min(chunk, shots − i·chunk)
shots with seed chunk_seed(seed, i) = the first 64-bit state of
SeedSequence(entropy=seed, spawn_key=(i,)) (seed + i is not used: two batches with adjacent seeds
would share chunk seeds and produce identical samples). Each chunk calls
clifft.sample_survivors(prog, shots=n_i, seed=chunk_seed, threads=…, batch_size="auto") once. clifft
contract (clifft_simulator.py): threads does not change results, batch_size does -> batch_size is
pinned to "auto"; threads is an execution detail (single process: default "auto"; multiprocess: 1
per worker). Hence summary = Σ_i chunk_i, independent of worker count, thread count, execution
order, and resumption (verified in tests/test_run_formal.py).

Statistical conventions as in fidelity_stats.py: keep_rate_raw = passed/shots, attempts_raw /
attempts_laplace, kept_err = logical_errors/passed (Wilson 95%). The fields of summary.json are a
superset of fidelity_stats.summarize; kept_err is the downstream p_init.

Cross-platform: no systemd-run; paths via pathlib throughout; multiprocessing uses fork where
available (Linux), otherwise spawn (Windows); each worker builds the circuit and compiles the clifft
program inside its child process (params are picklable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import numpy as np  # noqa: E402

import injection_circuit as circuits  # noqa: E402

#: files of this module entering the manifest code inventory (relative to the module dir); all files
#: under _vendor/ are added on top (see code_files)
MODULE_FILES = ["run_formal.py", "injection_circuit.py", "circuit_schedule.py", "check_variants.py",
                "exact_t_mode.py", "postselection_mask.py", "clifft_simulator.py", "fidelity_stats.py", "noise_audit.py"]
RESULTS_DIR = MODULE_DIR / "results"   # parent of the default out-root for new batches (one subdirectory per mode T/Y/S below)
ENV_CHECK_KEYS = ("python", "numpy", "stim", "clifft", "system", "machine")
CLI_DEFAULTS = {"style": circuits.DEFAULT_INJECT_STYLE, "mode": "T", "p": 1e-3, "noise": "uniform",
                "check": circuits.DEFAULT_CHECK, "schedule": circuits.DEFAULT_SCHEDULE, "chunk": 100_000_000}
#: CLI args compared against the manifest on resume
#: --mode Y defaults (effective only in the Y branch; an explicit CLI value wins)
Y_DEFAULTS = {"check": "double", "schedule": "compact"}
#: output semantics per mode as recorded in manifest/summary
MODE_SEMANTICS = {
    "T": 'exact T: the S-version text is rewritten by exact_t_mode (S->T; Y group -> T-dagger X T sandwich) before clifft sampling; kept_err = downstream p_init (T version)',
    "S": 'S proxy (legacy convention; no swap): inject S_DAG; output Y^7=+1 means Ybar=-1; obs reads Y^7',
    "Y": '|Y> version: after swapping S<->S_DAG inject S|+>; noiseless output Y^7=-1 means Ybar=+1 (Ybar:=iXbarZbar=-Y^7; paper, Notation, item (viii)); aligned with route-2 input Ybar=+1; tail boundary reads -Y^7=Ybar; obs = Ybar readout xor final check (Gidney double notation); kept_err = downstream P_INIT_Y (Y-version p_init)',
}
RESUME_CHECK_ARGS = ("style", "mode", "p", "noise", "check", "schedule", "shots", "chunk", "seed")
BATCH_SIZE = "auto"                 # value pinned by clifft_simulator.BATCH_POLICY (changing it breaks cross-run comparability)
SEED_DERIVATION = "chunk_seed(seed, i) = SeedSequence(entropy=seed, spawn_key=(i,)).generate_state(1, uint64)[0]"

_W: dict = {}


# =====================================================================================
# Circuits and seeds
# =====================================================================================
def chunk_seed(seed: int, i: int) -> int:
    """clifft seed for chunk i (64-bit, uniquely determined by seed and i)."""
    return int(np.random.SeedSequence(entropy=int(seed), spawn_key=(int(i),)).generate_state(1, dtype=np.uint64)[0])


def build_texts(params: dict) -> dict:
    """params -> the three circuit texts (LF) and derived info. input = the text actually fed to
    clifft (in T mode, the rewritten text)."""
    import exact_t_mode as tmode
    noiseless = circuits.make_cultivation_circuit(inject_style=params["style"], check=params["check"],
                                                  schedule=params["schedule"])
    if params["mode"] == "Y":
        import circuit_schedule
        if params["schedule"] != "compact":
            raise NotImplementedError("--mode Y is defined only for schedule='compact' (the swap is done on the compact step table)")
        noiseless = circuit_schedule.y_target_compact(noiseless)
    noisy = circuits.make_noisy_circuit(noiseless, p=params["p"], noise=params["noise"])
    s_text = circuits.circuit_text(noisy)
    input_text = tmode.to_t_mode_text(s_text) if params["mode"] == "T" else s_text
    return {"noiseless": noiseless, "noisy": noisy, "noiseless_text": circuits.circuit_text(noiseless),
            "noisy_text": s_text, "input_text": input_text}


def _crlf_sha(text: str) -> str:
    """sha256 of a circuit file as stored in the run dir (written with CRLF)."""
    return hashlib.sha256(text.replace("\n", "\r\n").encode("utf-8")).hexdigest()


CIRCUIT_FILES = {"cult_noiseless.stim": "noiseless_text", "cult_noisy.stim": "noisy_text",
                 "cult_input.clifft.txt": "input_text"}


def circuit_sha256(texts: dict) -> dict:
    return {name: _crlf_sha(texts[key]) for name, key in CIRCUIT_FILES.items()}


def compile_program(texts: dict):
    import clifft_simulator as simulate
    import postselection_mask as postselect
    return simulate.compile_program(texts["input_text"], postselect.full_postselection_mask(texts["noisy"]))


# =====================================================================================
# worker
# =====================================================================================
def _worker_init(params: dict, threads) -> None:
    """Once per process: build the circuit and compile the clifft program."""
    texts = build_texts(params)
    _W.update(params=params, prog=compile_program(texts), threads=threads)


def run_chunk(i: int) -> dict:
    """Chunk i: sample, persist atomically, return the record (including CPU seconds)."""
    import clifft
    params, prog = _W["params"], _W["prog"]
    n = min(params["chunk"], params["shots"] - i * params["chunk"])
    s = chunk_seed(params["seed"], i)
    t0, c0 = time.perf_counter(), time.process_time()
    r = clifft.sample_survivors(prog, shots=n, seed=s, threads=_W["threads"], batch_size=BATCH_SIZE)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    rec = {"chunk": i, "seed": s, "shots": int(r.total_shots), "passed": int(r.passed_shots),
           "discards": int(r.discards), "logical_errors": int(r.logical_errors),
           "observable_ones": [int(x) for x in r.observable_ones],
           # process_time can round a sub-tick chunk to zero on Windows
           "wall_s": wall, "cpu_s": cpu if cpu > 0 else wall}
    if rec["shots"] != n or rec["passed"] + rec["discards"] != n or rec["logical_errors"] > rec["passed"]:
        raise AssertionError(f"chunk {i} counts are not conserved: {rec}")
    out = Path(params["run_dir"]) / "chunks" / f"chunk_{i:06d}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    os.replace(tmp, out)
    return rec


# =====================================================================================
# manifest, environment, code inventory
# =====================================================================================
def code_files() -> list[str]:
    vendor = sorted(p.relative_to(MODULE_DIR).as_posix() for p in (MODULE_DIR / "_vendor").rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts)
    return MODULE_FILES + vendor


def code_sha256() -> dict:
    return {f: hashlib.sha256((MODULE_DIR / f).read_bytes()).hexdigest() for f in code_files()}


def clifft_version() -> str:
    """clifft version: error if neither importlib.metadata nor clifft.__version__ provides one (no
    hardcoding); error also if the two disagree."""
    from importlib.metadata import PackageNotFoundError, version
    import clifft
    meta = None
    try:
        meta = version("clifft")
    except PackageNotFoundError:
        pass
    attr = getattr(clifft, "__version__", None)
    if meta is None and attr is None:
        raise RuntimeError("cannot obtain the clifft version (neither importlib.metadata nor clifft.__version__ has it); refusing to start a batch")
    if meta is not None and attr is not None and str(meta) != str(attr):
        raise RuntimeError(f"clifft version mismatch: metadata {meta} != __version__ {attr}")
    return str(meta if meta is not None else attr)


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    import stim
    return {"python": platform.python_version(), "numpy": np.__version__, "stim": stim.__version__,
            "clifft": clifft_version(), "system": platform.system(), "machine": platform.machine(),
            "platform": platform.platform(), "node": platform.node(), "cpu": _cpu_model(),
            "cpu_count": os.cpu_count()}


def make_params(args, run_dir: Path) -> dict:
    mode = CLI_DEFAULTS["mode"] if args.mode is None else args.mode

    def g(name):
        if getattr(args, name) is not None:
            return getattr(args, name)
        return Y_DEFAULTS[name] if mode == "Y" and name in Y_DEFAULTS else CLI_DEFAULTS[name]

    P = dict(style=g("style"), mode=g("mode"), p=float(g("p")), noise=g("noise"), check=g("check"),
             schedule=g("schedule"), dcolor=3, basis=circuits.DEFAULT_BASIS, shots=int(args.shots),
             chunk=int(g("chunk")), seed=int(args.seed), run_dir=str(run_dir))
    if P["shots"] <= 0 or P["chunk"] <= 0:
        raise ValueError("shots and chunk must be positive")
    return P


def default_run_id(P: dict) -> str:
    return f"{P['style']}-{P['mode']}-{P['check']}-{P['schedule']}-shots{P['shots']}-formal-seed{P['seed']}"


def default_out_root(mode) -> Path:
    """Default out-root for new batches: this module's results/<mode>/."""
    return RESULTS_DIR / (CLI_DEFAULTS["mode"] if mode is None else mode)


def new_manifest(P: dict, texts: dict, prog, workers: int, threads) -> dict:
    import circuit_schedule
    import exact_t_mode as tmode
    import noise_audit
    import postselection_mask as postselect
    audit = noise_audit.audit_noise_steps(texts["noisy"], P["p"], noise=P["noise"])
    n_chunks = -(-P["shots"] // P["chunk"])
    return {
        "run_id": Path(P["run_dir"]).name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "params": P,
        "n_chunks": n_chunks,
        "seed_derivation": SEED_DERIVATION,
        "batch_policy": {"threads": 'execution detail; does not affect results (single process defaults to auto; one per process in multiprocessing)', "batch_size": BATCH_SIZE},
        "execution": {"workers": workers, "threads": threads},
        "mode_semantics": MODE_SEMANTICS[P["mode"]],
        "postselection": 'full mask (all detectors; perfectionist)',
        "circuits": circuit_sha256(texts),
        "noise_writing": circuits.noise_writing(P["schedule"], P["noise"]),
        "circuit_info": {
            "num_qubits": int(texts["noisy"].num_qubits), "num_detectors": int(texts["noisy"].num_detectors),
            "body_steps": circuit_schedule.body_steps(texts["noiseless"]),
            "rule5_census": circuit_schedule.rule5_census(texts["noiseless"]),
            "detector_summary": postselect.detector_coordinate_summary(texts["noisy"]),
            "tmode_report": tmode.tmode_report(texts["noisy_text"]),
            "peak_active_width": int(prog.peak_active_width),
            "noise_audit": {"ok": audit["ok"], "steps": audit["steps"], "counts": audit["counts"]},
        },
        "code_sha256": code_sha256(),
        "env": environment(),
        "semantics": 'keep_rate_raw = passed/shots; kept_err = logical_errors/passed (Wilson95) = downstream p_init; summary = sum over chunks (chunk i seed in seed_derivation)',
        "circuit_source": 'vendored (_vendor/; see PROVENANCE.md) + check_variants.py + circuit_schedule.py (compact rules 1-6 direct noise writing is also in circuit_schedule.py)',
    }


def resume_diffs(args, man: dict) -> list[str]:
    """Resume consistency check: returns difference descriptions (empty = consistent)."""
    P = man["params"]
    diffs = []
    for key in RESUME_CHECK_ARGS:
        v = getattr(args, key, None)
        if v is not None and type(P[key])(v) != P[key]:
            diffs.append(f"param {key}: CLI {v!r} != manifest {P[key]!r}")
    cur, old = code_sha256(), man["code_sha256"]
    for f in sorted(set(cur) | set(old)):
        if cur.get(f) != old.get(f):
            diffs.append(f"code {f}: current {cur.get(f)} != manifest {old.get(f)}")
    env = environment()
    for key in ENV_CHECK_KEYS:
        if env.get(key) != man["env"].get(key):
            diffs.append(f"env {key}: current {env.get(key)!r} != manifest {man['env'].get(key)!r}")
    if not diffs:      # with code and environment matching, the circuits should match; still verified once more (in case a dependency change alters circuit construction)
        sha = circuit_sha256(build_texts(P))
        for name in CIRCUIT_FILES:
            if sha[name] != man["circuits"].get(name):
                diffs.append(f"circuit {name} sha256: current {sha[name]} != manifest {man['circuits'].get(name)}")
    return diffs


# =====================================================================================
# Summary
# =====================================================================================
def load_chunks(run_dir: Path) -> dict[int, dict]:
    return {int(f.stem.split("_")[1]): json.loads(f.read_text(encoding="utf-8"))
            for f in (run_dir / "chunks").glob("chunk_*.json")}


def summarize(run_dir: Path) -> dict:
    """Read the manifest and the on-disk chunks -> summary.json (fields are a superset of
    fidelity_stats.summarize); partial=True when chunks are missing."""
    import fidelity_stats as stats
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    P = man["params"]
    recs = load_chunks(run_dir)
    for i, r in recs.items():
        n = min(P["chunk"], P["shots"] - i * P["chunk"])
        if not (0 <= i < man["n_chunks"]) or r["seed"] != chunk_seed(P["seed"], i) or r["shots"] != n:
            raise AssertionError(f"chunk {i} does not match the manifest chunking/seed: {r}")
    shots = sum(r["shots"] for r in recs.values())
    passed = sum(r["passed"] for r in recs.values())
    errors = sum(r["logical_errors"] for r in recs.values())
    k = len(recs[min(recs)]["observable_ones"]) if recs else 1
    obs = [sum(r["observable_ones"][j] for r in recs.values()) for j in range(k)]
    wall = sum(r["wall_s"] for r in recs.values())
    cpu = sum(r["cpu_s"] for r in recs.values())
    s = {"run_id": man["run_id"], **{x: P[x] for x in ("style", "mode", "p", "noise", "check", "schedule")},
         "partial": len(recs) < man["n_chunks"], "n_chunks": man["n_chunks"], "n_chunks_done": len(recs),
         "planned_shots": P["shots"]}
    if shots:
        s.update(stats.keep_stats(shots, shots - passed))
        s.update(stats.kept_error_stats(passed, errors))
    else:
        s.update(shots=0, passed=0, logical_errors=0)
    s["mode_semantics"] = man.get("mode_semantics", MODE_SEMANTICS.get(P["mode"]))
    s.update(observable_ones=obs, seconds=wall, seed=P["seed"], seed_derivation=man["seed_derivation"],
             batch_policy=man["batch_policy"],
             timing={"chunk_wall_s_sum": wall, "cpu_s": cpu,
                     "cpu_s_per_shot": cpu / shots if shots else None,
                     "wall_s_per_shot": wall / shots if shots else None},
             circuits=man["circuits"])
    (run_dir / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


# =====================================================================================
# Execution
# =====================================================================================
def _log(run_dir: Path, msg: str) -> None:
    print(msg, flush=True)
    with open(run_dir / "run.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {msg}\n")


def pending_chunks(run_dir: Path, n_chunks: int) -> list[int]:
    done = set(load_chunks(run_dir))
    return [i for i in range(n_chunks) if i not in done]


def execute(run_dir: Path, man: dict, workers: int, threads) -> dict:
    """Run the pending chunks of run_dir and summarize; _COMPLETE is written last, only after all
    chunks are on disk. Returns the summary."""
    params = {**man["params"], "run_dir": str(run_dir)}
    todo = pending_chunks(run_dir, man["n_chunks"])
    _log(run_dir, f"[run] {run_dir.name}: {man['n_chunks']} chunks ({len(todo)} pending), workers={workers} threads={threads}")
    t0 = time.time()
    if todo:
        with open(run_dir / "timing.jsonl", "a", encoding="utf-8") as tim:
            def record(k, r):
                _log(run_dir, f"chunk {r['chunk']} n={r['shots']} passed={r['passed']} err={r['logical_errors']} "
                              f"{r['wall_s']:.1f}s cpu {r['cpu_s']:.1f}s | {k}/{len(todo)} elapsed {time.time() - t0:.0f}s")
                tim.write(json.dumps({x: r[x] for x in ("chunk", "shots", "wall_s", "cpu_s")}) + "\n")
                tim.flush()

            if workers <= 1:
                _worker_init(params, threads)
                for k, i in enumerate(todo, 1):
                    record(k, run_chunk(i))
            else:
                import multiprocessing as mp
                ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
                with ctx.Pool(workers, initializer=_worker_init, initargs=(params, threads)) as pool:
                    for k, r in enumerate(pool.imap_unordered(run_chunk, todo), 1):
                        record(k, r)
    s = summarize(run_dir)
    if not s["partial"]:
        (run_dir / "_COMPLETE").write_text(f"{run_dir.name} complete {datetime.now().astimezone().isoformat()}\n",
                                           encoding="utf-8")
    _log(run_dir, f"[done] {run_dir.name} wall {time.time() - t0:.0f}s partial={s['partial']} "
                  f"keep={s.get('keep_rate_raw')} kept_err={s.get('kept_err')} errors={s.get('logical_errors')}")
    return s


def _threads(args):
    if args.threads is not None:
        return args.threads if args.threads == "auto" else int(args.threads)
    return "auto" if args.workers <= 1 else 1


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI (defaults are all None so that resume can tell 'explicitly given' from 'not given'; the
    effective defaults are in CLI_DEFAULTS)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=circuits.INJECT_STYLES, default=None, help="injection style (default unitary)")
    ap.add_argument("--mode", choices=("S", "T", "Y"), default=None,
                    help="T = exact T (default, formal convention); Y = |Y⟩ variant (defaults double+compact, S<->S_DAG swap); S = S surrogate")
    ap.add_argument("--p", type=float, default=None, help="physical error rate (default 1e-3)")
    ap.add_argument("--noise", choices=circuits.NOISE_MODELS, default=None, help="noise model (default uniform)")
    ap.add_argument("--check", choices=circuits.CHECKS, default=None, help="d=3 check (default zflag; --mode Y defaults to double)")
    ap.add_argument("--schedule", choices=circuits.SCHEDULES, default=None, help="schedule (default compact)")
    ap.add_argument("--shots", type=int, default=None, help="required for a new batch; cannot be extended once recorded in the manifest")
    ap.add_argument("--seed", type=int, default=None, help="required for a new batch (chunk seeds derive from it, see the header)")
    ap.add_argument("--chunk", type=int, default=None, help=f"shots per chunk (default {CLI_DEFAULTS['chunk']:.0e})")
    ap.add_argument("--workers", type=int, default=1, help="number of worker processes (default 1: single process, clifft multithreaded)")
    ap.add_argument("--threads", default=None,
                    help="clifft threads per process or auto (default: auto when workers=1, else 1); does not affect results")
    ap.add_argument("--run-id", default=None,
                    help="default <style>-<mode>-<check>-<schedule>-shots<N>-formal-seed<seed>")
    ap.add_argument("--out-root", default=None,
                    help="parent directory for run dirs (default: this module's results/<mode>/, one subdirectory per mode T/Y/S)")
    ap.add_argument("--resume", default=None, help="resume an existing run directory")
    ap.add_argument("--summarize", default=None, help="summarize an existing run directory only")
    return ap


def main(argv=None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.summarize:
        s = summarize(Path(args.summarize))
        print(json.dumps({x: s.get(x) for x in ("partial", "shots", "keep_rate_raw", "kept_err",
                                                "kept_err_wilson95_lo", "kept_err_wilson95_hi", "logical_errors")}))
        return 0

    if args.resume:
        run_dir = Path(args.resume)
        man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if (run_dir / "_COMPLETE").exists():
            print(f"[skip] {run_dir} already has _COMPLETE; nothing to do")
            return 0
        diffs = resume_diffs(args, man)
        if diffs:
            print("[abort] resume consistency check failed (not resuming):\n  " + "\n  ".join(diffs))
            return 2
        _log(run_dir, "[resume]")
        execute(run_dir, man, args.workers, _threads(args))
        return 0

    if args.shots is None or args.seed is None:
        ap.error("--shots and --seed are required (a new batch must be given an explicitly fresh seed)")
    out_root = Path(args.out_root) if args.out_root is not None else default_out_root(args.mode)
    P = make_params(args, out_root)
    run_dir = out_root / (args.run_id or default_run_id(P))
    if run_dir.exists():
        print(f"[abort] run directory already exists: {run_dir} (use --resume to continue)")
        return 2
    P["run_dir"] = str(run_dir)
    texts = build_texts(P)                       # build the circuits and capture the environment first (no empty dir left behind on error)
    prog = compile_program(texts)
    man = new_manifest(P, texts, prog, args.workers, _threads(args))
    (run_dir / "chunks").mkdir(parents=True)
    for name, key in CIRCUIT_FILES.items():
        circuits.save_circuit_text(texts[key], run_dir / name)
    (run_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    execute(run_dir, man, args.workers, _threads(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
