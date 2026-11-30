"""Cross-platform acceptance for the patched magna (0.1.0+bc.selmany1): the Linux build and the Windows build
(cross-compiled win_amd64 wheel) run the same script.

Not a pytest case (the file name does not start with test_); depends only on the standard library + numpy + the
installed magna, imports this module's magna_fast / gate by repository-relative path; only with --make-route2 does it call the switching module read-only to build the
route-2 circuits; it never reads or writes any results/.

    Linux:  python -I -B magna_accel/tests/platform_acceptance.py --out <json> [--make-route2 <tmp dir>]
    Windows: python -I -B -X utf8 magna_accel\\tests\\platform_acceptance.py --out <json> [--make-route2 <tmp dir>]
    (or --route2 <X.magna> ... to pass existing circuit files directly)
    Reconciliation: python platform_acceptance.py --compare <linux.json> <windows.json>

Blocking items (any FAIL -> exit code 1):
  E  environment: magna distribution version = 0.1.0+bc.selmany1, the native core has the batch entry
     sample_selected_many, and the native core sha256 equals the value of this platform's vendored wheel
     (--allow-unvendored downgrades a self-built core to a warning).
  C  external Python controllers (ControllerRegistry + CONTROL[...] + POSTSELECT, the same two examples as the
     controller smoke checks): 3-bit repetition-code majority vote (p=0.1, 20000 shots, seed 7) and a small true-T
     example (4000 shots, seed 9) within |z| < 5 of the exact values; controller call count = shots.
  X  exact quantities: the brute gate (gate.run_gate, fixture double circuit, 2 975 653 pairs) with 96 malignant
     pairs, accept-and-wrong mass within relative 1e-12 of the reference, per-pair identical; plus a sha256 over
     the exact (acceptance, error) of the full single-fault set and 20000 fixed weight-3 combinations, bitwise
     equal to the Linux reference value.
  R  route-2 smoke (run only when --route2 is given): magna.run (no decoder, postselection per the file's
     POSTSELECT) acceptance within |z| < 5 of the same-seed Linux reference (when the text sha256 matches; else
     the numbers are only reported).
  S  parsing and sampling: after C and X, parse one more fresh circuit and run magna.run (an unshimmed Windows
     build fails to parse in exactly this order); the Windows build additionally has its .pyd import table
     checked (pure-Python PE parsing): it must import only api-ms-win-crt-*/KERNEL32/python3XX and must not import
     __pctype_func.
Reference items (reported but not blocking): whether S's estimates are bitwise equal to the Linux build (see
"Cross-platform consistency" in vendor/magna/PROVENANCE.md: sampling sequences are bitwise identical, but Windows
threads run x87 with 53-bit precision control, so long-double statistics accumulation may differ in the last
digit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import sysconfig
import time
from pathlib import Path

MOD = Path(__file__).resolve().parents[1]                  # magna_accel
FIX = MOD / "tests" / "fixtures"
if str(MOD) not in sys.path:
    sys.path.insert(0, str(MOD))

VERSION = "0.1.0+bc.selmany1"
# native core sha256 (file name -> value); see "Products" in vendor/magna/PROVENANCE.md
VENDORED_NATIVE = {
    "_native.cpython-313-x86_64-linux-gnu.so": "b7027352bf1a85424c3cf35dabc17337fa1955a310fec6e27b6df52b89dc14a6",
    "_native.cp313-win_amd64.pyd": "a66ea83b85b79fc1aed5f5bf15adfe9d3e1c8641bb8d2798dd5cc9bf2d3ee38d",
}
# Reference values obtained by running this script with the Linux build (vendored manylinux wheel); the
# Windows build is checked against these.
LINUX_REF = {
    "X_fingerprint_sha256": "caed3c241eae9fcb1d4c0012d6f2fc9d867c75a8f2a981b693dd2bf0502a3897",
    "S": {"estimates": {"acceptance": "0.0113", "error": "0.0", "conditional_error": "0.0", "moments": "[]"},
          "standard_errors": {"acceptance": "0.0007474245327600698", "error": "0.0", "conditional_error": "0.0", "moments": "[]"}},
    # route-2 ell=5 CATM3_Z (le3-postselected .magna, built as in switching/checks/catm3z_le3.py); key = text sha256
    "R": {
        "2300c804e62bc242d1091e0b3720a73eefed67d3de50b836c76e6e344f0e5513":
            {"file": "CATM3_Z_r2.le3.magna", "shots": 200000, "seed": 11, "acceptance": 0.0552825, "acceptance_se": 0.0005110056571141439, "error": 0.034291640625, "error_se": 0.00038288186712931216},
        "c613b0aa504864147ad534e8cc8fcb1604f86d2d17f88109f66202a97d645db7":
            {"file": "CATM3_Z_r7.le3.magna", "shots": 200000, "seed": 11, "acceptance": 0.0552825, "acceptance_se": 0.0005110056571141439, "error": 0.0544685986328125, "error_se": 0.0005045502277986254},
    },
}
# magna.run options for route 2, identical to DEFAULT_OPTS in switching/checks/catm3z_le3.py
ROUTE2_OPTS = {"max_path_bits": 65536, "max_doubled_path_bits": 131072, "max_quotient_rank": 12,
               "max_terms": 4096, "history_sampler": "affine_support"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def z_of(a: float, b: float, se: float) -> float:
    return (a - b) / se if se > 0 else (0.0 if a == b else math.inf)


def pe_imports(path: Path) -> dict[str, list[str]]:
    """PE32+ import table (DLL -> imported symbol names), parsed in pure Python; used to check that the .pyd imports
    only DLLs shipped with Windows and does not import __pctype_func."""
    import struct
    b = path.read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    assert b[pe:pe + 4] == b"PE\0\0"
    nsec, opt_size = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    assert struct.unpack_from("<H", b, opt)[0] == 0x20B                    # PE32+
    imp_rva = struct.unpack_from("<I", b, opt + 112 + 8)[0]                 # data directory 1 = import table
    secs = [struct.unpack_from("<IIII", b, opt + opt_size + 40 * i + 8) for i in range(nsec)]

    def off(rva):
        for vsize, va, rawsize, raw in secs:
            if va <= rva < va + max(vsize, rawsize):
                return raw + rva - va
        raise ValueError(hex(rva))

    def cstr(o):
        return b[o:b.index(b"\0", o)].decode("ascii")

    out, d = {}, off(imp_rva)
    while True:
        oft, _, _, name, ft = struct.unpack_from("<IIIII", b, d)
        if name == 0:
            break
        syms, t = [], off(oft or ft)
        while True:
            v = struct.unpack_from("<Q", b, t)[0]
            if v == 0:
                break
            syms.append(f"#{v & 0xFFFF}" if v >> 63 else cstr(off(v & 0x7FFFFFFF) + 2))
            t += 8
        out[cstr(off(name))] = syms
        d += 20
    return out


# ---------------------------------------------------------------------------------------------------------------------
def item_E(allow_unvendored: bool) -> dict:
    import magna
    from importlib import metadata
    from magna import _native
    so = Path(_native.__file__)
    got = sha256_file(so)
    exp = VENDORED_NATIVE.get(so.name)
    ver = metadata.version("magna-quantum")
    batch = hasattr(_native, "sample_selected_many")
    sha_ok = exp is not None and got == exp
    ok = ver == VERSION and batch and (sha_ok or allow_unvendored)
    res = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
               ext_suffix=sysconfig.get_config_var("EXT_SUFFIX"), magna_file=magna.__file__, version=ver,
               native=so.name, native_sha256=got, native_expected=exp, native_matches_vendored=sha_ok,
               has_batch_entry=batch)
    if so.suffix == ".pyd":
        imp = pe_imports(so)
        res["pe_imports"] = {k: len(v) for k, v in imp.items()}
        # the Windows build must not import __pctype_func (the dangling libc++ classic ctype table; see
        # vendor/magna/win_pctype_shim.c)
        res["imports_pctype_func"] = any("__pctype_func" in v for v in imp.values())
        sysdll = all(k.lower().startswith(("api-ms-win-crt-", "kernel32", "python3")) for k in imp)
        res["imports_only_system_dlls"] = sysdll
        ok = ok and not res["imports_pctype_func"] and sysdll
    res["ok"] = ok
    return res


def item_C() -> dict:
    from itertools import product
    from magna import ControllerRegistry, parse_circuit, run
    calls = {"n": 0}

    def majority(bits, config):
        calls["n"] += 1
        return (int(sum(bits) >= 2),)

    reg = ControllerRegistry()
    reg.register("majority", majority, version="1")
    p = 0.1
    txt = (f"X_ERROR({p}) 0 1 2\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
           "CONTROL[majority] det[0] det[1] det[2] -> ctrl[0]\nOBSERVABLE_INCLUDE(0) rec[-1] ctrl[0]\n")
    r = run(parse_circuit(txt, controllers=reg), task={"schema_version": 1, "error_observables": [0]},
            shots=20000, seed=7)
    exact = 0.0
    for b in product([0, 1], repeat=3):
        pr = 1.0
        for x in b:
            pr *= p if x else 1 - p
        if b[2] != int(sum(b) >= 2):
            exact += pr
    rep = dict(status=r["status"], route=r["route"], error=r["estimates"]["error"],
               se=r["standard_errors"]["error"], exact=exact, calls=calls["n"],
               z=z_of(r["estimates"]["error"], exact, r["standard_errors"]["error"]))
    calls["n"] = 0
    txt2 = (f"H 0\nT 0\nZ_ERROR({p}) 0\nCX 0 1\nCX 0 2\nCX 0 3\nM 1 2 3\nDETECTOR rec[-3]\nDETECTOR rec[-2]\n"
            "DETECTOR rec[-1]\nCONTROL[majority] det[0] det[1] det[2] -> ctrl[0]\nCX ctrl[0] 0\nT_DAG 0\nH 0\nM 0\n"
            "OBSERVABLE_INCLUDE(0) rec[-1]\nPOSTSELECT ctrl[0]\n")
    r2 = run(parse_circuit(txt2, controllers=reg), task={"schema_version": 1, "error_observables": [0]},
             shots=4000, seed=9)
    # exact values: the ancillas are Z copies of qubit 0, majority vote = measured value m; postselecting ctrl=0
    # keeps half; back in |0> after T-dagger H, measuring again errs half of the time
    tg = dict(status=r2["status"], route=r2["route"], acceptance=r2["estimates"]["acceptance"],
              acceptance_se=r2["standard_errors"]["acceptance"], error=r2["estimates"]["error"],
              error_se=r2["standard_errors"]["error"], exact_acceptance=0.5, exact_error=0.25, calls=calls["n"])
    tg["z_acceptance"] = z_of(tg["acceptance"], 0.5, tg["acceptance_se"])
    tg["z_error"] = z_of(tg["error"], 0.25, tg["error_se"])
    ok = (rep["status"] == "complete" and rep["calls"] == 20000 and abs(rep["z"]) < 5
          and tg["status"] == "complete" and tg["calls"] == 4000 and abs(tg["z_acceptance"]) < 5 and abs(tg["z_error"]) < 5)
    return dict(ok=ok, repetition=rep, tgate=tg)


def item_X() -> dict:
    import numpy as np
    import gate
    import magna_fast as mf
    t0 = time.perf_counter()
    fc = mf.FastCircuit(str(FIX / "enum_double_uniform_T.magna"), nobs=1)
    ref = json.loads((FIX / "enum_double_uniform_T.ref.json").read_text(encoding="utf-8"))
    g = gate.run_gate(fc, ref=ref, loop=False)
    acc1, err1 = fc.evaluate([[i] for i in range(fc.n)])
    rng = np.random.default_rng(20261022)                         # PCG64: the same sequence on every platform
    tri = np.sort(np.stack([rng.choice(fc.n, 3, replace=False) for _ in range(20000)]), axis=1).astype(np.int64)
    acc3, err3 = fc.evaluate(tri)
    h = hashlib.sha256()
    for a in (acc1, err1, acc3, err3, tri):
        h.update(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes())
    fp = h.hexdigest()
    vec = g["vec"]
    exact_ok = bool(g["gate_pass"] and g["n_singles"] == 2444 and vec["n_classes"] == 534
                    and vec["n_pairs"] == 2_975_653 == g["brute"]["n_pairs"] and vec["w2_n_malignant"] == 96
                    and abs(vec["w2_accept_wrong_mass"] - 2.5461303839809965e-07) <= 1e-12 * 2.5461303839809965e-07
                    and g["per_pair_identical"] and g["ref"]["ref_hits_reevaluated_identical"])
    ref_fp = LINUX_REF["X_fingerprint_sha256"]
    fp_ok = ref_fp is None or fp == ref_fp
    return dict(ok=exact_ok and fp_ok, gate_pass=g["gate_pass"], n_singles=g["n_singles"], n_classes=vec["n_classes"],
                n_pairs=vec["n_pairs"], w2_n_malignant=vec["w2_n_malignant"],
                w2_accept_wrong_mass=repr(vec["w2_accept_wrong_mass"]),
                brute_w2_accept_wrong_mass=repr(g["brute"]["w2_accept_wrong_mass"]),
                per_pair_identical=g["per_pair_identical"], per_pair_mismatch=g["per_pair_mismatch"],
                ref_hits_reevaluated_identical=g["ref"]["ref_hits_reevaluated_identical"],
                w3_sum_error=repr(float(err3.sum())), w3_n_malignant=int((err3 > 0).sum()),
                fingerprint_sha256=fp, fingerprint_linux_ref=ref_fp,
                fingerprint_matches_linux=None if ref_fp is None else fp == ref_fp,
                seconds=round(time.perf_counter() - t0, 1))


def item_S() -> dict:
    """Same-seed magna.run (the fixture's route-2 ell=3 zflag_b1 p-sector circuit, physical sampling). Being able
    to parse and finish is the blocking criterion: this item runs after C (which first builds a std::regex) and X
    (which first imports numpy, and importing numpy calls setlocale) -- exactly the order in which an unshimmed
    Windows build fails to parse under Wine ("invalid instruction syntax" 1:1); whether the estimates are bitwise
    equal to the Linux build is a reference item only."""
    import magna
    path = FIX / "l3_r2_sync_zflag_b1_ring.base.magna"
    comp = magna.compile_circuit(magna.load_circuit(str(path)), task={"schema_version": 1, "error_observables": [0]})
    r = magna.run(comp, shots=20000, seed=5)
    out = dict(ok=r["status"] == "complete", status=r["status"], route=r["route"],
               estimates={k: repr(v) for k, v in r["estimates"].items()},
               standard_errors={k: repr(v) for k, v in r["standard_errors"].items()})
    ref = LINUX_REF["S"]
    if ref is not None:
        out["bitwise_equal_linux"] = out["estimates"] == ref["estimates"] and out["standard_errors"] == ref["standard_errors"]
        out["max_rel_diff_linux"] = max(abs(float(out["estimates"][k]) - float(v)) / max(abs(float(v)), 1e-300)
                                        for k, v in ref["estimates"].items() if k != "moments")
    return out


def item_R(paths: list[str], shots: int, seed: int) -> dict:
    import magna
    rows = []
    ok = True
    for p in paths:
        text = Path(p).read_bytes()
        sha = hashlib.sha256(text).hexdigest()
        nobs = 10                                              # route-2 ell=5: 2l T-basis readouts
        task = {"schema_version": 1, "error_observables": list(range(nobs))}
        t0 = time.perf_counter()
        comp = magna.compile_circuit(magna.load_circuit(str(p)), task=task, options=dict(ROUTE2_OPTS))
        tc = time.perf_counter() - t0
        t0 = time.perf_counter()
        r = magna.run(comp, shots=shots, seed=seed)
        row = dict(file=Path(p).name, sha256=sha, shots=shots, seed=seed, status=r["status"], route=r["route"],
                   acceptance=r["estimates"]["acceptance"], acceptance_se=r["standard_errors"]["acceptance"],
                   error=r["estimates"].get("error"), error_se=r["standard_errors"].get("error"),
                   compile_s=round(tc, 2), sample_s=round(time.perf_counter() - t0, 2))
        ref = LINUX_REF["R"].get(sha)
        if ref is not None and ref["shots"] == shots and ref["seed"] == seed:
            se = math.hypot(row["acceptance_se"], ref["acceptance_se"])
            row["linux_ref_acceptance"] = ref["acceptance"]
            row["z_vs_linux"] = z_of(row["acceptance"], ref["acceptance"], se)
            row["linux_ref_error"] = ref["error"]
            row["z_error_vs_linux"] = z_of(row["error"], ref["error"], math.hypot(row["error_se"], ref["error_se"]))
            row["bitwise_equal_linux"] = (repr(row["acceptance"]) == repr(ref["acceptance"])
                                          and repr(row["error"]) == repr(ref["error"]))
            ok = ok and abs(row["z_vs_linux"]) < 5 and abs(row["z_error_vs_linux"]) < 5 and r["status"] == "complete"
        else:
            row["linux_ref_acceptance"] = None
            ok = ok and r["status"] == "complete"
        rows.append(row)
    return dict(ok=ok, runs=rows)


def make_route2(out_dir: str, rounds=(2, 7)) -> list[str]:
    """(Optional) Build the route-2 ell=5 CATM3_Z le3-postselected .magna circuits from the switching module
    (read-only calls, the same ones as switching/checks/catm3z_le3.py)."""
    sw = MOD.parent / "switching"
    if str(sw) not in sys.path:
        sys.path.insert(0, str(sw))
    from routes.route2 import build_route2
    from to_magna import convert
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in rounds:
        sc = build_route2(p=1e-3, rounds13=r, version="clifft", coords=False)
        dets = [i for i, x in enumerate(sc.detector_layer) if x <= 3]
        p = out / f"CATM3_Z_r{r}.le3.magna"
        p.write_bytes(convert(sc.circuit, dets).encode())          # written as bytes: \n endings on Windows too
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------------------------------------------------
def compare(a_path: str, b_path: str) -> int:
    A = json.loads(Path(a_path).read_text(encoding="utf-8"))
    B = json.loads(Path(b_path).read_text(encoding="utf-8"))
    print(f"A = {a_path}  ({A['E']['platform']}, {A['E']['native']})")
    print(f"B = {b_path}  ({B['E']['platform']}, {B['E']['native']})")
    for k in ("w2_accept_wrong_mass", "brute_w2_accept_wrong_mass", "w3_sum_error", "fingerprint_sha256"):
        print(f"X {k}: {'SAME' if A['X'][k] == B['X'][k] else 'DIFF'}  {A['X'][k]} | {B['X'][k]}")
    for name in ("repetition", "tgate"):
        a, b = A["C"][name], B["C"][name]
        for k in ("error", "acceptance"):
            if k in a:
                se = a.get(f"{k}_se", a.get("se"))
                print(f"C {name}.{k}: {'SAME' if repr(a[k]) == repr(b[k]) else 'DIFF'}  {a[k]!r} | {b[k]!r}  "
                      f"rel {abs(a[k] - b[k]) / max(abs(a[k]), 1e-300):.2e}  z {z_of(a[k], b[k], math.sqrt(2) * se):+.3f}")
    for k, v in A["S"]["estimates"].items():
        w = B["S"]["estimates"].get(k)
        print(f"S {k}: {'SAME' if v == w else 'DIFF'}  {v} | {w}")
    ra = {r["sha256"]: r for r in A.get("R", {}).get("runs", [])}
    for r in B.get("R", {}).get("runs", []):
        q = ra.get(r["sha256"])
        if q and q["shots"] == r["shots"] and q["seed"] == r["seed"]:
            se = math.hypot(q["acceptance_se"], r["acceptance_se"])
            print(f"R {r['file']}: acceptance {'SAME' if repr(q['acceptance']) == repr(r['acceptance']) else 'DIFF'}  "
                  f"{q['acceptance']!r} | {r['acceptance']!r}  z {z_of(r['acceptance'], q['acceptance'], se):+.3f}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="result JSON (default: print only)")
    ap.add_argument("--route2", nargs="*", default=[], help="route-2 .magna files (item R)")
    ap.add_argument("--make-route2", default=None, metavar="DIR",
                    help="first build CATM3_Z_r{2,7}.le3.magna from the switching module into DIR and add them to item R "
                         "(numbers only, no reference check, when the texts differ from the Linux reference)")
    ap.add_argument("--route2-shots", type=int, default=200000)
    ap.add_argument("--route2-seed", type=int, default=11)
    ap.add_argument("--allow-unvendored", action="store_true",
                    help="only warn when the native core sha256 is not the vendored value")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    t0 = time.perf_counter()
    res = {"script_sha256": sha256_file(Path(__file__))}
    res["E"] = item_E(a.allow_unvendored)
    print("E", "PASS" if res["E"]["ok"] else "FAIL", res["E"]["native"], res["E"]["native_sha256"][:16],
          "vendored" if res["E"]["native_matches_vendored"] else "NOT vendored", flush=True)
    res["C"] = item_C()
    print("C", "PASS" if res["C"]["ok"] else "FAIL", "rep z %+.3f" % res["C"]["repetition"]["z"],
          "T z_acc %+.3f z_err %+.3f" % (res["C"]["tgate"]["z_acceptance"], res["C"]["tgate"]["z_error"]), flush=True)
    res["X"] = item_X()
    print("X", "PASS" if res["X"]["ok"] else "FAIL", "malignant", res["X"]["w2_n_malignant"], "mass",
          res["X"]["w2_accept_wrong_mass"], "fingerprint", res["X"]["fingerprint_sha256"][:16],
          "matches linux" if res["X"]["fingerprint_matches_linux"] else res["X"]["fingerprint_matches_linux"],
          f"{res['X']['seconds']} s", flush=True)
    try:
        res["S"] = item_S()
    except Exception as e:                                     # noqa: BLE001 — a parse failure is recorded as FAIL, not a crash
        res["S"] = dict(ok=False, error=f"{type(e).__name__}: {e}", estimates=None)
    print("S", "PASS" if res["S"]["ok"] else "FAIL", res["S"]["estimates"], "bitwise_equal_linux (ref)",
          res["S"].get("bitwise_equal_linux"), flush=True)
    route2 = list(a.route2) + (make_route2(a.make_route2) if a.make_route2 else [])
    if route2:
        try:
            res["R"] = item_R(route2, a.route2_shots, a.route2_seed)
        except Exception as e:                                 # noqa: BLE001
            res["R"] = dict(ok=False, error=f"{type(e).__name__}: {e}", runs=[])
            print("R error", res["R"]["error"], flush=True)
        for r in res["R"]["runs"]:
            print("R", r["file"], "acc %.6f ± %.6f" % (r["acceptance"], r["acceptance_se"]),
                  "err %.6f" % r["error"], "z_vs_linux acc", r.get("z_vs_linux"), "err", r.get("z_error_vs_linux"),
                  "bitwise", r.get("bitwise_equal_linux"), f"{r['sample_s']} s", flush=True)
        print("R", "PASS" if res["R"]["ok"] else "FAIL")
    blocking = [k for k in ("E", "C", "X", "S", "R") if k in res and not res[k]["ok"]]
    res["blocking_failed"] = blocking
    res["seconds"] = round(time.perf_counter() - t0, 1)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("ACCEPTANCE", "PASS" if not blocking else "FAIL " + ",".join(blocking), f"({res['seconds']} s)")
    sys.exit(0 if not blocking else 1)


if __name__ == "__main__":
    main()
