# -*- coding: utf-8 -*-
"""Platform-acceptance script for the relay_bp_bc fast build - run before starting a formal batch on
a new platform (for example a Windows machine; self-testable on Linux).

Usage (from the repository root; nothing under any results/ directory is read or written, temporary
directories come from the system temp dir and are removed on exit):
  Linux self-test: python decoder_soft_output_filter/tests/platform_acceptance.py --out <report.json>
  Windows:         python decoder_soft_output_filter\\tests\\platform_acceptance.py --out acceptance_win.json
Options: --out report JSON path; --workers number of spawn workers for the smoke run (default 2);
--skip-run-formal; --allow-unvendored (downgrade "extension sha256 != vendored" to a warning when the
wheel was built locally); --print-reference (print this machine's reference fingerprints only, for
updating the constants below on Linux).
Exit codes: 0 = all blocking items passed (warnings allowed); 1 = a blocking item failed; 2 = usage error.

Blocking items (same-machine, platform-independent equalities; any FAIL means do not start a batch):
  E  environment: relay-bp-bc == 0.2.2+bc.fast1; the installed extension module (Linux .so /
     Windows .pyd) has the sha256 of this platform's vendored build (relay_fast.VENDORED_BUILDS;
     test_installed_builds); the vendored wheels under vendor/relay_bp_bc/wheels are complete and intact
     (test_vendored_wheels_integrity).
  A  gate A: the fast build per row == a fresh relay_bp 0.1.0 decoder per row
     (tests/test_relay_bc_gates.py::test_gate_a_*, prod / alt). Requires relay_bp 0.1.0 to be
     installed (it is not part of this release); otherwise SKIP with a warning.
  C  gate C and pinned values: row-seed pinning, corpus coverage, single-process shuffle / split /
     cache, 2 spawn workers, run-level seed (tests/test_relay_bc_gates.py).
  D  SoftOutputDecoder fast-backend determinism gate (all of tests/test_soft_output_fast.py).
  R  run_formal smoke: the route-1 default circuit, 600 shots / 3 chunks, 1 worker serial vs
     --workers N --start-method spawn, all chunk fields bitwise equal (switching module's
     run/run_formal.py).
Reference items (non-blocking, difference statistics only; a Windows batch is not reconciled bitwise
against a Linux batch, only the statistical conventions must match):
  B  gate B: the fast build's output vs the Linux reference-build expected values
     (tests/fixtures/relay_bc_corpus_expected_ref.npz), per field: differing row counts and max
     difference.
  L  libm fingerprint: over all distinct priors of the corpus and the route-1 decoder (Relay full
     graph + both sectors), x = (1-p)/p - math.log (= this platform's C library log; Rust's f64::ln
     uses the same one) vs np.log, and the sector log(p/(1-p)) via np.log, each compared against the
     correctly rounded value (decimal, 60 digits): the counts of differing values (f64 and f32).
     Linux (glibc 2.39) is all zeros; zero here as well => the Relay prior LLRs are bitwise identical
     to Linux.
  S  circuit and sampling fingerprints: the route-1 default circuit text sha256, the sha256 of the
     DEM's distinct prior set (the DEM no longer passes through a text round-trip, so the priors are
     immune to stim's printing precision), the syndrome sha256 of 200 shots sampled directly with a
     fixed seed, and the all-fields sha256 of each smoke chunk, compared against the Linux reference
     values below (stim sampling and numpy/BLAS may differ across platforms; a difference is not a
     failure).
"""
from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                      # decoder_soft_output_filter/tests
MODULE_ROOT = HERE.parent                                   # decoder_soft_output_filter
REPO_ROOT = MODULE_ROOT.parent                              # repository root
SWITCHING = REPO_ROOT / "switching"
for _p in (str(MODULE_ROOT), str(HERE), str(SWITCHING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.dont_write_bytecode = True

SMOKE_SEED, SMOKE_SHOTS, SMOKE_CHUNK = 20261020, 600, 200
CHUNK_FIELDS = ("first_layer", "decoded", "raw_obs", "resid", "g_eff", "gap", "g_eff_aug", "gap_aug", "q_balanced",
                "converged", "iterations", "decode_ok")

#: Linux reference fingerprints (glibc 2.39, numpy 2.5.3, stim 1.16.0, CPU without AVX-512; generated
#: with --print-reference, with the route-1 Relay-BP parameters of paper Table V)
LINUX_REFERENCE = json.loads(r"""
{
 "chunk_field_sha256": {
  "chunk_000000.npz": {
   "converged": "8e335f34281b9beee9c3c0b84bbbe534dd0b5d4165003e734ee0f43b0f86ce11",
   "decode_ok": "8e335f34281b9beee9c3c0b84bbbe534dd0b5d4165003e734ee0f43b0f86ce11",
   "decoded": "8e335f34281b9beee9c3c0b84bbbe534dd0b5d4165003e734ee0f43b0f86ce11",
   "first_layer": "93383a63732ebeea7519072a3ac5f81d39e0a34b2f559888751b7166a9616196",
   "g_eff": "4efea24030719c2822b8e649048679a93b063b320428ae41a0baa60dd3d2daae",
   "g_eff_aug": "b6ba21a0e12611f8881e7c97c5e8cb5208602c2ebfb6af0ab4377695ac106ba1",
   "gap": "4efea24030719c2822b8e649048679a93b063b320428ae41a0baa60dd3d2daae",
   "gap_aug": "dd6456256d3a016991d54bd6a5355bf8f35f2cf241af61119b0dba714f4d1b8e",
   "iterations": "f752fd14c6cb47857efce15922cc02a072fe0b70e4b2980f4b3399533d1eb572",
   "q_balanced": "5d8763d15d15cf30902aebf757d9d35dfbebd29d4b5a0fb81b986b8d0719b6f5",
   "raw_obs": "59ac4c8e84862d8d754b8ecf056c0a50cc56f90148d5293c8be88c5e0cf65ef7",
   "resid": "1677faecb5a2213760763e9f008d1933bdfb557b6d5a912c12eb7df781465373"
  },
  "chunk_000001.npz": {
   "converged": "62043106990ef924786fd4f0ec69f55e9ac5724d85b82a02e277a90e41279692",
   "decode_ok": "62043106990ef924786fd4f0ec69f55e9ac5724d85b82a02e277a90e41279692",
   "decoded": "62043106990ef924786fd4f0ec69f55e9ac5724d85b82a02e277a90e41279692",
   "first_layer": "5e29924b8fb75363665d91ce94abce91ef3d8819707c9c2bad69fcb779c4fca1",
   "g_eff": "17fd24e18be2c452a75c27661c5dc554fd19605be085923fcec8a7d1f02405b6",
   "g_eff_aug": "24843e23dfc996e86e30f44b14408c9469c365f0ab12398485bc78dea33ed112",
   "gap": "17fd24e18be2c452a75c27661c5dc554fd19605be085923fcec8a7d1f02405b6",
   "gap_aug": "b8a58b6b99a571f69de521756c1973222f019c7bb45799c7fb314c80a924d2ac",
   "iterations": "6405bdcde462a237bf3ad8a3934294ffaf305063031a8b1628a403a1296c34e6",
   "q_balanced": "1405f0288f9c967e476e192c1b959ea3d051a9b7ff95fdca2f0dae06b8d70468",
   "raw_obs": "20a9a1c6df8d1044ebddf0024b478679d121c94363868c66d87ef9d50ae2cfd2",
   "resid": "462d5e0744323bc792c921fb28c21155fe7e6fa2ed27bb6b3b1892a0ab7ea4ea"
  },
  "chunk_000002.npz": {
   "converged": "88caf7fd78815865ba0bdac2be8691d22b13a7f7814126fdd0f8c00837ccf84a",
   "decode_ok": "88caf7fd78815865ba0bdac2be8691d22b13a7f7814126fdd0f8c00837ccf84a",
   "decoded": "88caf7fd78815865ba0bdac2be8691d22b13a7f7814126fdd0f8c00837ccf84a",
   "first_layer": "8cc838c7f23e2d3e5ac2a80401d7174cb5972a40b0438889814a56c2c85d6685",
   "g_eff": "7f65b363504f5939765d6bd5237f84e4a85ba7c5f7f8f7a5f70c94d61af4249a",
   "g_eff_aug": "1ac0750191bec6bdef3512e9eced1759eb74c1b3de8f2cf8f201445569c76177",
   "gap": "7f65b363504f5939765d6bd5237f84e4a85ba7c5f7f8f7a5f70c94d61af4249a",
   "gap_aug": "7c85cf1bc36fc7a29de6fa49981f1912887b79c4cf43904c98830a10c2b41257",
   "iterations": "cc938d319ed7353af40de653fcff7144d74318008735a649b381699315b55500",
   "q_balanced": "fca84117daa8eae726f487c969b9f8fb5598ed4aab5dab0e6ae57f49f78d188f",
   "raw_obs": "35edbc49f58a9a246321c9fba61b9b337720c60a6618127e214902ab8e9e5c8f",
   "resid": "6f471e928b7192c66297fd6cc02993c52b29979efd0154fae50cd1ad9bae1d22"
  }
 },
 "circuit_sha256": "69332efc96a07cb0723a3a3a484e17848b1e1d2af51cbc623cf1be7e5b4baee4",
 "relay_priors_distinct_sha256": "0d302ca7d9b0076473ad4c6cdb9d6d08e7ee9821abb7d814e9013db5f3b6aa76",
 "sector_priors_distinct_sha256": [
  "5ab28e199cad39dc628b41cccb9fe4584bc846111c40d834f5bbc587b53567ef",
  "d849d6fda2099ab24354c78c7669650e3dfa79bac3b5bb246d4da01e7bc1ad28"
 ],
 "stim_sample_dets_sha256": "538895fcfcfbb6130a6bbf5ff8b1a67f7b55663a838e4d8161aece6ca4386912",
 "stim_sample_obs_sha256": "92f8d22216f615c2d52b43ba3a105bf45d768490eda4a0d2d9b1cbb816517bd0"
}
""")

# pytest groups: (code, description, list of node ids)
PYTEST_GROUPS = (
    ("E", "environment: extension module = this platform's vendored build; wheels intact",
     ["tests/test_relay_bc_gates.py::test_installed_builds",
      "tests/test_relay_bc_gates.py::test_vendored_wheels_integrity"]),
    ("A", "gate A: == a fresh relay_bp 0.1.0 decoder per row",
     ["tests/test_relay_bc_gates.py::test_gate_a_anchor_to_relay_bp_010"]),
    ("C", "gate C and pinned values: row seeds, corpus coverage, shuffle/split/cache, 2 spawn workers, run-level seed",
     ["tests/test_relay_bc_gates.py::test_row_seed_pinned", "tests/test_relay_bc_gates.py::test_corpus_coverage",
      "tests/test_relay_bc_gates.py::test_gate_c_order_batches_cache",
      "tests/test_relay_bc_gates.py::test_gate_c_two_workers",
      "tests/test_relay_bc_gates.py::test_run_seed_changes_seeds_not_semantics"]),
    ("D", "SoftOutputDecoder fast-backend determinism gate", ["tests/test_soft_output_fast.py"]),
)


# =====================================================================================
def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _environment() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    from _vendor.relay_fast import installed_extension, python_tag, vendored_build

    def ver(d):
        try:
            return version(d)
        except PackageNotFoundError:
            return None
    bc_ver, ext, ext_sha = installed_extension()
    b = vendored_build()
    simd = None
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats      # numpy 2.x
        simd = sorted(k for k, v in feats.items() if v and k.startswith(("AVX", "FMA", "SSE4")))
    except Exception:  # noqa: BLE001 - report information only
        pass
    return {"python": sys.version.split()[0], "python_tag": python_tag(), "platform": platform.platform(),
            "system": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
            "numpy": np.__version__, "scipy": ver("scipy"), "stim": ver("stim"), "ldpc": ver("ldpc"),
            "relay_bp": ver("relay-bp"), "relay_bp_bc": bc_ver, "ext_path": ext, "ext_sha256": ext_sha,
            "vendored_build": b, "ext_matches_vendored": b is not None and ext_sha == b["ext_sha256"],
            "numpy_cpu_features": simd}


def _run_pytest(nodeids: list[str]) -> dict:
    """Run pytest in a subprocess (cwd = the decoder module root); returns counts and tail output."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *nodeids]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(MODULE_ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = p.stdout + p.stderr
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)", out)}
    skips = [ln.strip() for ln in out.splitlines() if ln.startswith("SKIPPED")]
    return {"returncode": p.returncode, "counts": counts, "skips": skips, "seconds": round(time.time() - t0, 1),
            "tail": "\n".join(out.strip().splitlines()[-25:])}


# =====================================================================================
# Reference item B: difference statistics of gate B against the Linux reference-build expected values
def gate_b_reference() -> dict:
    import relay_bc_corpus as C
    z = np.load(C.EXPECTED_REF, allow_pickle=False)
    e = {k: z[k] for k in z.files}
    inp = C.load_inputs()
    res = {}
    for name in C.SUBCORPORA:
        rows, params, precision = C.subcorpus(name, inp)
        dec = C.make_decoder(params, precision=precision)
        r = dec.decode_uncached(inp["det"][rows], return_posteriors=True, return_decoding=True)
        got = {
            "seeds": r["seeds"], "observables": r["predicted"], "success": r["converged"],
            "iterations_raw": r["iterations_raw"], "num_conv_legs": r["n_conv_legs"],
            "num_executed_sets": r["num_executed_sets"], "quality": r["decoding_quality"],
            "decoding_packed": np.packbits(r["decoding"], axis=1, bitorder="little"),
            "post_digest": C.post_digest(r["posterior_ratios"]),
            "post_full": np.ascontiguousarray(r["posterior_ratios"][:C.N_POST_FULL], dtype="<f8"),
        }
        fields = {}
        for key, g in got.items():
            w = e[f"{name}_{key}"]
            if w.shape != g.shape or w.dtype != g.dtype:
                fields[key] = {"rows_differ": None, "note": f"shape/dtype {w.dtype}{w.shape} vs {g.dtype}{g.shape}"}
                continue
            if w.ndim == 1:
                diff = w.view(np.uint8).reshape(w.shape[0], -1) != g.view(np.uint8).reshape(g.shape[0], -1)
            else:
                diff = w.reshape(w.shape[0], -1).view(np.uint8) != g.reshape(g.shape[0], -1).view(np.uint8)
            nd = int(diff.any(axis=1).sum())
            item = {"rows_differ": nd, "rows": int(w.shape[0])}
            if nd and w.dtype.kind == "f":
                fin = np.isfinite(w) & np.isfinite(g)
                item["max_abs_diff"] = float(np.max(np.abs(w[fin] - g[fin]))) if fin.any() else None
                item["max_rel_diff"] = float(np.max(np.abs(w[fin] - g[fin]) /
                                                    np.maximum(np.abs(w[fin]), np.finfo(np.float64).tiny)))
            fields[key] = item
        if not np.array_equal(e[f"{name}_rows"], rows):
            fields["rows"] = {"rows_differ": None, "note": "sub-corpus row indices differ from the fixture"}
        res[name] = {"rows": int(rows.shape[0]), "fields": fields,
                     "bitwise_equal": all(f.get("rows_differ") == 0 for f in fields.values())}
    return res


# =====================================================================================
# Reference items L / S: libm and circuit fingerprints
_CTX = decimal.Context(prec=60)


def _cr_log(x: float) -> float:
    """Correctly rounded ln(x) (decimal at 60 digits, then IEEE round-to-nearest to double;
    platform-independent)."""
    return float(_CTX.ln(decimal.Decimal(x)))


def _log_check(xs: np.ndarray) -> dict:
    """On xs: math.log (the C library log) and np.log, each compared against the correctly rounded
    value (counts of differing values, f64 and f32)."""
    xs = np.unique(np.asarray(xs, dtype=np.float64))
    cr = np.array([_cr_log(float(v)) for v in xs])
    ml = np.array([math.log(float(v)) for v in xs])
    nl = np.log(xs)
    f32 = lambda a: a.astype(np.float32)  # noqa: E731
    return {"n_distinct": int(xs.size),
            "math_log_f64_ne_cr": int((ml != cr).sum()), "math_log_f32_ne_cr": int((f32(ml) != f32(cr)).sum()),
            "np_log_f64_ne_cr": int((nl != cr).sum()), "np_log_f32_ne_cr": int((f32(nl) != f32(cr)).sum())}


def _route1_default():
    from run import run_formal as rf
    args = rf.build_arg_parser().parse_args(["--route", "1", "--shots", "1", "--seed", "1"])
    P = rf.make_params(args, Path(tempfile.gettempdir()))
    return rf, P, rf.build_circuit(P)


def fingerprints() -> dict:
    import relay_bc_corpus as C
    from soft_output_decoder import SoftOutputDecoder
    rf, P, sw = _route1_default()
    info = rf.circuit_info(sw)
    dec = SoftOutputDecoder(sw, seed=1, row_cache_size=0)
    relay_p = np.asarray(dec.relay_inputs.error_priors, dtype=np.float64)
    sec_p = [np.asarray(s["priors"], dtype=np.float64) for s in dec.sectors]
    corpus_p = np.asarray(C.load_inputs()["priors"], dtype=np.float64)
    allp = np.unique(np.concatenate([corpus_p, relay_p, *sec_p]))
    out = {
        "circuit_sha256": info["sha256"],
        "relay_priors_distinct_sha256": _sha256_bytes(np.unique(relay_p).astype("<f8").tobytes()),
        "sector_priors_distinct_sha256": [_sha256_bytes(np.unique(s).astype("<f8").tobytes()) for s in sec_p],
        # Rust uses ln((1-p)/p); SoftOutputDecoder sectors use np.log(p/(1-p))
        "log_prior_ratio": _log_check((1.0 - allp) / allp),
        "log_sector_logp": _log_check(np.concatenate([s / (1.0 - s) for s in sec_p])),
    }
    return out


# =====================================================================================
# Blocking item R: run_formal smoke (1 worker serial vs N workers spawn)
def _chunks(run_dir: Path) -> dict:
    out = {}
    for f in sorted((run_dir / "chunks").glob("chunk_*.npz")):
        with np.load(f) as z:
            out[f.name] = {k: z[k].copy() for k in z.files}
    return out


def run_formal_smoke(workers: int) -> dict:
    from run import run_formal as rf
    with tempfile.TemporaryDirectory(prefix="bc_platform_acceptance_") as tmp:
        base = ["--route", "1", "--shots", str(SMOKE_SHOTS), "--chunk", str(SMOKE_CHUNK), "--seed", str(SMOKE_SEED),
                "--out-root", tmp]
        t0 = time.time()
        rc1 = rf.main(base + ["--run-id", "w1", "--workers", "1"])
        t1 = time.time()
        # --allow-seed-overlap: the spawn rerun deliberately repeats the w1 batch
        # (same seed interval) to check bitwise reproducibility; without the flag
        # the seed-interval guard added later aborts the second batch.
        rc2 = rf.main(base + ["--run-id", "spawn", "--workers", str(workers), "--start-method", "spawn",
                              "--allow-seed-overlap"])
        t2 = time.time()
        a, b = _chunks(Path(tmp) / "w1"), _chunks(Path(tmp) / "spawn")
        diffs = []
        if set(a) != set(b):
            diffs.append(f"chunk file sets differ: {sorted(a)} vs {sorted(b)}")
        for name in sorted(set(a) & set(b)):
            for k in sorted(set(a[name]) | set(b[name])):
                x, y = a[name].get(k), b[name].get(k)
                if x is None or y is None or x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    diffs.append(f"{name}:{k}")
        man = json.loads((Path(tmp) / "w1" / "manifest.json").read_text(encoding="utf-8"))
        digests = {name: {k: _sha256_bytes(np.ascontiguousarray(v).tobytes()) for k, v in sorted(a[name].items())}
                   for name in sorted(a)}
        sw = rf.build_circuit(man["params"])
        # stim sampling fingerprint (direct sampling of SMOKE_CHUNK shots with the same seed;
        # independent of run_formal's chunk-seed derivation)
        dets, obs = sw.circuit.compile_detector_sampler(seed=SMOKE_SEED).sample(SMOKE_CHUNK, separate_observables=True)
        decoded = int(sum(int(c["decoded"].sum()) for c in a.values()))
        return {"returncodes": [rc1, rc2], "workers": workers, "chunks": len(a), "decoded_shots": decoded,
                "bitwise_equal": rc1 == 0 and rc2 == 0 and not diffs and len(a) == -(-SMOKE_SHOTS // SMOKE_CHUNK),
                "diffs": diffs[:20], "seconds_serial": round(t1 - t0, 1), "seconds_spawn": round(t2 - t1, 1),
                "relay_manifest": {k: man["relay"].get(k) for k in ("wheel", "wheel_sha256", "so_sha256",
                                                                     "so_matches_vendored_wheel")},
                "circuit_sha256": man["circuit"]["sha256"],
                "stim_sample_dets_sha256": _sha256_bytes(np.packbits(dets, axis=1, bitorder="little").tobytes()),
                "stim_sample_obs_sha256": _sha256_bytes(np.packbits(obs, axis=1, bitorder="little").tobytes()),
                "chunk_field_sha256": digests}


# =====================================================================================
def _compare_reference(fp: dict | None, smoke: dict | None) -> dict:
    """Reference item S: compare against LINUX_REFERENCE (items without a reference value record None)."""
    ref = LINUX_REFERENCE
    out = {}
    if fp is not None:
        for k in ("circuit_sha256", "relay_priors_distinct_sha256", "sector_priors_distinct_sha256"):
            out[k] = None if k not in ref else fp[k] == ref[k]
    if smoke is not None:
        for k in ("stim_sample_dets_sha256", "stim_sample_obs_sha256"):
            out[k] = None if k not in ref else smoke[k] == ref[k]
        rc = ref.get("chunk_field_sha256")
        if rc is not None:
            out["chunk_fields_equal"] = {f"{c}:{k}": smoke["chunk_field_sha256"].get(c, {}).get(k) == v
                                         for c, d in rc.items() for k, v in d.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="report JSON path")
    ap.add_argument("--workers", type=int, default=2, help="spawn worker count of the run_formal smoke (>= 2)")
    ap.add_argument("--skip-run-formal", action="store_true")
    ap.add_argument("--allow-unvendored", action="store_true",
                    help="only warn when the installed extension is not this platform's vendored build (locally built)")
    ap.add_argument("--print-reference", action="store_true", help="print this machine's reference fingerprints (JSON) and exit")
    args = ap.parse_args(argv)
    if args.workers < 2:
        ap.error("--workers >= 2")

    if args.print_reference:
        import contextlib
        fp = fingerprints()
        with contextlib.redirect_stdout(sys.stderr):
            sm = run_formal_smoke(args.workers)
        ref = {k: fp[k] for k in ("circuit_sha256", "relay_priors_distinct_sha256", "sector_priors_distinct_sha256")}
        ref.update({k: sm[k] for k in ("stim_sample_dets_sha256", "stim_sample_obs_sha256", "chunk_field_sha256")})
        print(json.dumps({"reference": ref, "log_checks": {k: fp[k] for k in ("log_prior_ratio", "log_sector_logp")},
                          "env": _environment()}, ensure_ascii=False, indent=1))
        return 0

    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "env": _environment(), "blocking": {}, "reference": {},
              "warnings": []}
    env = report["env"]
    print(f"[env] {env['platform']} | Python {env['python']} | numpy {env['numpy']} | stim {env['stim']} | "
          f"ldpc {env['ldpc']} | relay_bp {env['relay_bp']} | relay_bp_bc {env['relay_bp_bc']}", flush=True)
    print(f"[env] extension module {env['ext_path']}\n      sha256 {env['ext_sha256']} | matches vendored: "
          f"{env['ext_matches_vendored']}", flush=True)
    if env["relay_bp"] is None:
        report["warnings"].append("relay_bp 0.1.0 is not installed: gate A (anchor to 0.1.0) will SKIP")

    for code, desc, nodes in PYTEST_GROUPS:
        print(f"[{code}] {desc} ...", flush=True)
        r = _run_pytest(nodes)
        failed = r["counts"].get("failed", 0) + r["counts"].get("error", 0) + r["counts"].get("errors", 0)
        passed = r["counts"].get("passed", 0)
        status = "PASS" if r["returncode"] == 0 and failed == 0 and passed > 0 else \
                 ("SKIP" if r["returncode"] in (0, 5) and failed == 0 and passed == 0 else "FAIL")
        if code == "E" and status == "FAIL" and args.allow_unvendored and env["relay_bp_bc"] is not None:
            status = "WARN"
            report["warnings"].append("extension module is not a vendored build (--allow-unvendored): "
                                      "manifest so_matches_vendored_wheel will be False")
        if r["skips"]:
            report["warnings"].extend(f"[{code}] {s}" for s in r["skips"])
        r["status"] = status
        report["blocking"][code] = r
        print(f"[{code}] {status} {r['counts']} ({r['seconds']} s)", flush=True)
        if status == "FAIL":
            print(r["tail"], flush=True)

    if not args.skip_run_formal:
        print(f"[R] run_formal smoke: 1 worker vs {args.workers} workers spawn ...", flush=True)
        try:
            sm = run_formal_smoke(args.workers)
            sm["status"] = "PASS" if sm["bitwise_equal"] else "FAIL"
        except Exception as exc:  # noqa: BLE001
            sm = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        report["blocking"]["R"] = {k: v for k, v in sm.items() if k != "chunk_field_sha256"}
        print(f"[R] {sm['status']} " + (f"({sm.get('seconds_serial')} s + {sm.get('seconds_spawn')} s, "
                                        f"{sm.get('decoded_shots')} shots decoded)" if "error" not in sm else sm["error"]),
              flush=True)
    else:
        sm = None

    print("[B] gate B reference item: vs the Linux reference-build expected values ...", flush=True)
    try:
        gb = gate_b_reference()
    except Exception as exc:  # noqa: BLE001
        gb = {"error": f"{type(exc).__name__}: {exc}"}
    report["reference"]["B"] = gb
    if "error" not in gb:
        for name, v in gb.items():
            bad = {k: f["rows_differ"] for k, f in v["fields"].items() if f.get("rows_differ") != 0}
            print(f"[B] {name}: {'bitwise equal' if v['bitwise_equal'] else 'differences ' + json.dumps(bad)}", flush=True)
    else:
        print(f"[B] error: {gb['error']}", flush=True)

    print("[L/S] libm and circuit fingerprints ...", flush=True)
    try:
        fp = fingerprints()
    except Exception as exc:  # noqa: BLE001
        fp = None
        report["reference"]["L"] = {"error": f"{type(exc).__name__}: {exc}"}
    if fp is not None:
        report["reference"]["L"] = {k: fp[k] for k in ("log_prior_ratio", "log_sector_logp")}
        print(f"[L] Relay priors ln((1-p)/p): {fp['log_prior_ratio']}", flush=True)
        print(f"[L] sector log(p/(1-p)): {fp['log_sector_logp']}", flush=True)
    report["reference"]["S"] = _compare_reference(fp, sm if sm and "error" not in sm else None)
    print("[S] matches the Linux reference fingerprints: " + json.dumps(
        {k: v for k, v in report["reference"]["S"].items() if k != "chunk_fields_equal"}, ensure_ascii=False), flush=True)
    cf = report["reference"]["S"].get("chunk_fields_equal")
    if cf:
        nbad = sum(1 for v in cf.values() if not v)
        print(f"[S] smoke chunk fields equal to Linux: {len(cf) - nbad}/{len(cf)}", flush=True)

    blocking_ok = all(v.get("status") in ("PASS", "SKIP", "WARN") for v in report["blocking"].values())
    if any(v.get("status") == "SKIP" for v in report["blocking"].values()):
        report["warnings"].append("a blocking group skipped entirely (see its skips)")
    report["verdict"] = "PASS" if blocking_ok else "FAIL"
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8",
                                  newline="\n")
    for w in report["warnings"]:
        print(f"[warn] {w}", flush=True)
    print(f"[verdict] {report['verdict']} (blocking items: " +
          ", ".join(f"{k}={v.get('status')}" for k, v in report["blocking"].items()) + ")", flush=True)
    return 0 if blocking_ok else 1


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):      # when redirected to a file on Windows the default is the
        if hasattr(_s, "reconfigure"):       # ANSI code page, which cannot encode non-ASCII output
            _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())
