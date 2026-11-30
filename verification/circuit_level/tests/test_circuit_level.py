"""Pytest wrappers for the circuit-level verification scripts.

Each group directory under ``verification/circuit_level/`` re-derives one
family of the paper's circuit-level numbers (minimum fault counts, the
flagged alternative, check-segment error contributions, hook-error
decomposition, layout connectivity, stage-1 exact enumerations, batched
switching algebra, volume constants). The tests run each script and compare
against the shipped references through the normaliser shared with the
code-level suite (wall-clock, memory, echo-back path and solver-witness
fields dropped; everything else byte-for-byte, except fixed-seed Monte Carlo
fractions and a few last-bit floating-point sums, which are compared with
statistical/floating-point tolerances). Runs heavier than ten minutes on the
reference platform are marked slow and excluded from the default run.

See ``../README.md`` for what each script verifies and its runtime.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent            # .../verification/circuit_level/tests
CIRCUIT_LEVEL = HERE.parent                        # .../verification/circuit_level
REPO_ROOT = CIRCUIT_LEVEL.parents[1]               # repository root
CODE_LEVEL_TESTS = REPO_ROOT / "verification" / "code_level" / "tests"
NORMALIZE = CODE_LEVEL_TESTS / "normalize_diff.py"

sys.path.insert(0, str(CODE_LEVEL_TESTS))
from normalize_diff import normalize  # noqa: E402  (shared with code_level)

# ---------------------------------------------------------------- helpers


def _run(script: Path, args: list[str], cwd: Path, timeout: int = 600) -> str:
    import os
    # Scripts print UTF-8 diagnostics; Windows pipes default to the ANSI code page.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env,
    )
    assert proc.returncode == 0, (
        f"{script.name} exited {proc.returncode}\n--- stdout tail ---\n"
        f"{proc.stdout[-2000:]}\n--- stderr tail ---\n{proc.stderr[-2000:]}"
    )
    return proc.stdout


def _assert_matches(produced: str, reference: Path) -> None:
    """Normalized compare against the shipped reference file."""
    ref = normalize(reference.read_text(encoding="utf-8"))
    got = normalize(produced)
    assert got == ref, (
        f"normalized mismatch against {reference.name}: "
        f"{len(got)} vs {len(ref)} lines; first diff at "
        f"{next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), '?')}"
    )


# JSON references carry timing/peak-memory fields the scripts record about
# their own run; everything else must match exactly.
_VOLATILE_JSON_KEYS = {"t_s", "t_dict_s", "peak_rss_MB", "peak_rss_MB_parent",
                       "peak_rss_MB_children_max", "sec", "seconds",
                       "seconds_total", "elapsed_s", "compile_s", "keys_s",
                       "us_per_draw", "us_per_pair", "sampling_seconds"}


def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in obj.items()
                if k not in _VOLATILE_JSON_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def _assert_json_matches(produced: Path, reference: Path) -> None:
    a = _strip_volatile(json.loads(produced.read_text(encoding="utf-8")))
    b = _strip_volatile(json.loads(reference.read_text(encoding="utf-8")))
    assert a == b, f"json mismatch against {reference.name}"


def _assert_volume_matches(produced: Path, reference: Path) -> None:
    """Same-seed Monte Carlo differs across sampler builds; pin the inputs
    and reference constants, and allow 5 sigma on the sampled fractions."""
    a = json.loads(produced.read_text(encoding="utf-8"))
    b = json.loads(reference.read_text(encoding="utf-8"))
    assert {k: a[k] for k in ("seed", "shots", "p")} == \
        {k: b[k] for k in ("seed", "shots", "p")}
    assert a["reference"] == b["reference"]
    assert set(a["survival_after"]) == set(b["survival_after"])
    for key, ref in b["survival_after"].items():
        got = a["survival_after"][key]
        assert got["total"] == ref["total"] and 0 <= got["kept"] <= got["total"]
        assert got["fraction"] == pytest.approx(got["kept"] / got["total"], abs=1e-12)
        sigma = math.sqrt(ref["fraction"] * (1 - ref["fraction"]) / ref["total"])
        assert abs(got["fraction"] - ref["fraction"]) <= 5 * sigma, (
            f"survival_after[{key}]: {got['fraction']} vs {ref['fraction']} (> 5 sigma)")


_SCRATCH_ROOTS: dict[str, Path] = {}

# Shipped reference files inside a scratch copy that must not survive the
# copy: the scripts refuse to overwrite an existing output.
_SCRATCH_CLEAN: dict[str, list[str]] = {
    "min_faults": [f"out/{c}.json" for c in
                   ("R1L3", "R1L5", "R2W1a", "R2W1b", "R2W2a", "R2W2b")],
    "w3_hooks": ["out/classes_pipe.json", "out/why_yy.json"],
    "stage1_exact": [f"out/enum_{v}_uniform_{m}.json" for v in
                     ("double", "zflag", "single2") for m in ("T", "S")]
    + ["out/zflag_compact.json", "out/zflag_compact_brute3.json"],
    "connectivity": ["out/bc7_layout.txt", "out/tree_eval.json",
                     "out/geometry.json", "out/layout.json"],
    "thm7_batched": [f"out/a_algebra_m{m}_l{a}{b}_k{k}.json" for m, a, b, k in
                     [(7, 5, 4, 1), (13, 5, 3, 1), (13, 5, 3, 2), (13, 5, 4, 1),
                      (13, 5, 4, 2), (13, 5, 5, 1), (13, 5, 5, 2)]]
    + ["out/f_logic_m13_l54_k2_s50.json", "out/f_logic_m7_l54_k1_s200.json",
       "out/c_test8.json"],
    "mirror_orientation": ["out/switch_distance_code_level.txt"],
    "volume": ["out/resample_arrival.json"],
}

# The repository-root modules the group scripts import; a fresh copy sits at
# the scratch root so the parents-based anchors resolve like in the real tree.
_SCRATCH_MODULES = ("bc_algebra", "steane_code_cultivation", "switching",
                    "decoder_soft_output_filter", "magna_accel")


def _scratch(rel: str) -> Path:
    """Scratch copy of ``CIRCUIT_LEVEL/rel`` at repository depth (scripts that
    write ``out/`` artifacts next to themselves must not touch the shipped
    tree)."""
    if rel not in _SCRATCH_ROOTS:
        root = Path(tempfile.mkdtemp(prefix="circuit_level_"))
        dst = root / "verification" / "circuit_level" / rel
        dst.parent.mkdir(parents=True)
        shutil.copytree(CIRCUIT_LEVEL / rel, dst,
                        ignore=shutil.ignore_patterns("__pycache__", "tests"))
        for victim in _SCRATCH_CLEAN.get(rel, []):
            (dst / victim).unlink(missing_ok=True)
        for module in _SCRATCH_MODULES:
            if (REPO_ROOT / module).is_dir():
                shutil.copytree(REPO_ROOT / module, root / module,
                                ignore=shutil.ignore_patterns(
                                    "__pycache__", "tests", "results"))
        _SCRATCH_ROOTS[rel] = root
    return _SCRATCH_ROOTS[rel] / "verification" / "circuit_level" / rel


# ---------------------------------------------------------------- min_faults


def test_gate_window() -> None:
    # stdout-only; the shipped out/gate_window.log is a run record.
    d = CIRCUIT_LEVEL / "min_faults"
    assert "GATE PASS" in _run(d / "gate_window.py", [], d, timeout=120)


@pytest.mark.parametrize("case", ["R1L3", "R1L5", "R2W1a", "R2W1b",
                                  "R2W2a", "R2W2b"])
def test_min_faults(case: str) -> None:
    # Paper II C: first switch (l=3 and l=5) has minimum 3 faults, second
    # switch minimum 4; the json reference pins the counts and the circuit
    # hash (R1L3 also bit-matches the switching test_distance pins).
    scratch = _scratch("min_faults")
    _run(scratch / "cl_enum.py", [case], scratch, timeout=300)
    _assert_json_matches(scratch / "out" / f"{case}.json",
                         CIRCUIT_LEVEL / "min_faults" / "out" / f"{case}.json")


# ---------------------------------------------------------------- w3_hooks


def test_w3_hooks_trace_and_classes() -> None:
    # The 70 malignant weight-3 triples decompose as 2 translation classes
    # x 35, each fault input-equivalent (210/210); 2 MB trace intermediate
    # regenerated on demand, only the classes json is shipped.
    scratch = _scratch("w3_hooks")
    _run(scratch / "trace_w3.py", ["--schedule", "pipe"], scratch, timeout=300)
    _run(scratch / "analyze_w3.py", [str(scratch / "out" / "trace_pipe.json")],
         scratch)
    _assert_json_matches(scratch / "out" / "classes_pipe.json",
                         CIRCUIT_LEVEL / "w3_hooks" / "out" / "classes_pipe.json")


def test_w3_hooks_why_yy() -> None:
    # Exactly 3 of the 15 two-qubit Paulis after a cx2 CX are
    # input-equivalent (XX, YY, ZZ); the other 12 light first-layer anchors.
    scratch = _scratch("w3_hooks")
    stdout = _run(scratch / "why_yy.py", [], scratch, timeout=120)
    assert stdout.count("(3/15)") == 2, stdout[-500:]
    _assert_json_matches(scratch / "out" / "why_yy.json",
                         CIRCUIT_LEVEL / "w3_hooks" / "out" / "why_yy.json")


# ---------------------------------------------------------------- flag30


@pytest.mark.parametrize("rounds13,tag", [(2, "F30_r2"), (7, "F30_r7")])
def test_flag30_build_bytes(rounds13: int, tag: str) -> None:
    # The F30 (flagged CATM3_Z) circuit is built from the shipped switching
    # module; the built clifft must equal the shipped reference circuit
    # out/F30/circ/<tag>.clifft.txt byte for byte (md5 r2 568a5f7d...,
    # r7 8bcfd345...).
    d = CIRCUIT_LEVEL / "flag30"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "circ"
        _run(d / "gen_f.py", ["--out", str(out), "--rounds13", str(rounds13),
                              "--tag", tag], d, timeout=300)
        built = (out / f"{tag}.clifft.txt").read_bytes()
    reference = (d / "out" / "F30" / "circ" / f"{tag}.clifft.txt").read_bytes()
    assert built == reference, f"{tag}.clifft.txt differs from the pinned md5"


def test_flag30_cheap_pipeline() -> None:
    # Light acceptance stages: md5 gates, p0 determinism, noise-model checks on
    # both segments, DEM singles (50,967 faults, A0 6.675e-3; check segment
    # 6,747 / 0.4681), brute gate on the check segment. The overall verdict
    # is the "pass" flag of the summary written to --out.
    d = CIRCUIT_LEVEL / "flag30"
    with tempfile.TemporaryDirectory() as td:
        _run(d / "val_f.py", ["--out", str(td), "--cheap"], d, timeout=600)
        summary = json.loads((Path(td) / "summary.json").read_text())
    assert summary["pass"] is True, summary.get("fail")


def test_flag30_acc_smoke() -> None:
    # The retention stage has no cheap mode inside val_f; a reduced-shot
    # direct run (le3 only) exercises the whole chain (fbuild build ->
    # to_magna convert -> magna compile/run) and lands within noise of the
    # reference 0.03840525 (sigma ~0.0014 at 2e4 shots, tolerance 7 sigma).
    d = CIRCUIT_LEVEL / "flag30"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "acc_smoke.json"
        _run(d / "acc_f30.py", ["--workdir", str(Path(td) / "wd"), "--post", "le3",
                                "--shots", "20000", "--seed", "11",
                                "--out", str(out)], d, timeout=1200)
        records = json.loads(out.read_text())
    assert len(records) == 1 and records[0]["post"] == "le3", records
    acc = records[0]["estimates"]["acceptance"]
    assert abs(acc - 0.03840525) < 0.01, acc


# ---------------------------------------------------------------- dcheck_deltas


def test_dcheck_deltas_cheap_pipeline() -> None:
    # Light stages of the baseline CATM3_Z error budget: shipped route2
    # circuit md5 gates (clifft 130bdc1c..., stim a12d5d44...), magna model
    # loads (49,257 singles / 22,588 linear classes; z_has_contacts False),
    # zbar123b text premise. Full weight-2/3/4 and dZbar enumerations are
    # the slow path (see the group README).
    d = CIRCUIT_LEVEL / "dcheck_deltas"
    with tempfile.TemporaryDirectory() as td:
        _run(d / "run_deltas.py", ["--out", str(td), "--cheap"], d, timeout=600)
        summary = json.loads((Path(td) / "summary.json").read_text())
    assert summary["pass"] is True, summary.get("fail")


def test_dcheck_zbar4_shipped_ring0() -> None:
    # Appendix D wrong-input budget, four further faults: the shipped ring-0
    # result of zbar4.py (full circuit, contrib 3.6709e-15) x 10 / A0 =
    # 3.8e-12; with weights 1-3 dZbar = 5.3e-10, and delta_3 + delta_4 +
    # dZbar(w1..w4) = 7.128e-10 (the paper's 7.1e-10; the same sum the
    # connectivity key numbers use for the current tree).
    d = CIRCUIT_LEVEL / "dcheck_deltas"
    ref = d / "out" / "CATM3_Z"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "zbar4_sum.json"
        _run(d / "zbar4_sum.py", ["--parts", str(ref / "zbar4_full_parts"),
                                  "--lower", str(ref / "summary.json"),
                                  "--out", str(out)], d, timeout=120)
        _assert_json_matches(out, ref / "zbar4_sum.json")
        s = json.loads(out.read_text())
    w = s["delta_by_weight"]
    assert s["rings_done"] == [0] and s["gates"][0]["n_mismatch"] == 0
    assert f"{w['w4']:.1e}" == "3.8e-12", w
    assert f"{s['delta_w1_w4']:.1e}" == "5.3e-10", s["delta_w1_w4"]
    st = json.loads((ref / "summary.json").read_text())["stages"]
    # Delta_3 (the 70 malignant three-fault combinations) and Delta_4 as
    # recorded by run_deltas.py in the shipped summary.json; the paper quotes
    # them as 9.8e-12 and 1.7e-10 (App. D).
    d3, d4 = st["w3_full"]["delta3_1mF"], st["w4_full"]["delta4"]
    assert f"{d3:.4e}" == "9.7716e-12" and f"{d3:.1e}" == "9.8e-12", d3
    assert f"{d4:.4e}" == "1.6983e-10" and f"{d4:.1e}" == "1.7e-10", d4
    total = d3 + d4 + s["delta_w1_w4"]
    assert f"{total:.3e}" == "7.128e-10" and f"{total:.1e}" == "7.1e-10", total


# ---------------------------------------------------------------- stage1_exact

_STAGE1_ENUMS = [  # (variant, mode, needs the sampled-acceptance normalization)
    ("double", "T", True), ("zflag", "T", False), ("single2", "T", False),
    ("double", "S", False), ("zflag", "S", False), ("single2", "S", False),
]


@pytest.fixture(scope="module")
def _stage1_circuits() -> Path:
    """Circuit snapshots + magna fixtures for the stage-1 enumerations, built
    once per session through the shipped steane_code_cultivation module."""
    scratch = _scratch("stage1_exact")
    (scratch / "out" / "mg").mkdir(parents=True, exist_ok=True)
    if not (scratch / "out" / "circ").is_dir():
        _run(scratch / "gen_variants.py", ["--out", "out/circ"], scratch,
             timeout=300)
        _run(scratch / "gen.py", ["out/circ"], scratch, timeout=300)
    return scratch


@pytest.mark.parametrize("variant,mode,pin_a0", _STAGE1_ENUMS)
def test_stage1_exact_enum(variant: str, mode: str, pin_a0: bool,
                           _stage1_circuits: Path) -> None:
    # True-T exact weight<=2 on the three d=3 check variants, all built
    # with the "gen" schedule (gen_variants.py), not the compact schedule
    # of the Stage-1 circuit of Fig. 9: the double check has 96 malignant
    # pairs in 4 hook configurations (3.70e-7 with the sampled acceptance
    # normalization); zflag and single2 have none. The S surrogate sees
    # none of them. On the compact Fig. 9 circuit (zflag) the weight 1 and
    # 2 counts come from out/zflag_compact.json (test_stage1_exact_w3);
    # the double check on the compact schedule is not enumerated.
    s = _stage1_circuits
    out = s / "out"                       # run_all.sh convention: cwd = out/,
    ext = "txt" if mode == "T" else "stim"  # circuit paths relative to it
    args = ["--circ", f"circ/{variant}_uniform_{mode}.{ext}",
            "--meta", f"circ/{variant}_uniform.meta.json",
            "--workdir", "mg",
            "--out", f"enum_{variant}_uniform_{mode}.json"]
    if pin_a0:
        args += ["--a0", "0.688365"]
    # single2 needs ~6 min on Linux and well over 10 min on Windows
    _run(s / "enum_exact.py", args, out, timeout=2400)
    _assert_json_matches(out / f"enum_{variant}_uniform_{mode}.json",
                         CIRCUIT_LEVEL / "stage1_exact" / "out"
                         / f"enum_{variant}_uniform_{mode}.json")


def test_stage1_exact_w3(_stage1_circuits: Path) -> None:
    # Weight<=3 exact on the zflag + compact circuit: delta_3 =
    # 3.1644e-7 over 143,224 malignant member triples, count identity
    # 1,941,794,088, with the per-member brute cross-check all-true.
    s = _stage1_circuits
    out = s / "out"                       # run_all.sh convention: cwd = out/
    _run(s / "w3.py", ["--magna", "circ/zflag_compact_T.magna",
                       "--tag", "zflag_compact", "--workers", "8"], out,
         timeout=600)
    _assert_json_matches(out / "zflag_compact.json",
                         CIRCUIT_LEVEL / "stage1_exact" / "out" / "zflag_compact.json")
    _run(s / "brute3.py", ["zflag_compact", "circ/zflag_compact_T.magna"],
         out, timeout=600)
    _assert_json_matches(out / "zflag_compact_brute3.json",
                         CIRCUIT_LEVEL / "stage1_exact" / "out"
                         / "zflag_compact_brute3.json")


# ---------------------------------------------------------------- connectivity


def test_connectivity_bc7_layout() -> None:
    # 5x7 toric placement: 70 data qubits (2/site), BC7 CX span <= 4; 105
    # cat qubits (3/site), cat-data max 1 (168 same-cell + 42 adjacent),
    # cat-cat span <= 5.
    scratch = _scratch("connectivity")
    _run(scratch / "bc7_layout.py", [], scratch, timeout=120)
    _assert_matches((scratch / "out" / "bc7_layout.txt").read_text(encoding="utf-8"),
                    CIRCUIT_LEVEL / "connectivity" / "out" / "bc7_layout.txt")


def test_connectivity_tree_eval() -> None:
    # Reference cat tree idles 19 qubit-steps; nearest+diagonal (king)
    # connectivity forces 156.
    scratch = _scratch("connectivity")
    _run(scratch / "tree_eval.py",
         ["out/tree_eval.json", "ref", "comb:col:2:3", "comb:col:0:3:king"],
         scratch, timeout=120)
    _assert_json_matches(scratch / "out" / "tree_eval.json",
                         CIRCUIT_LEVEL / "connectivity" / "out" / "tree_eval.json")


def test_connectivity_geometry_layout() -> None:
    scratch = _scratch("connectivity")
    _run(scratch / "geometry.py", ["out/geometry.json"], scratch, timeout=120)
    _run(scratch / "layout.py", ["out/layout.json"], scratch, timeout=120)
    _assert_json_matches(scratch / "out" / "geometry.json",
                         CIRCUIT_LEVEL / "connectivity" / "out" / "geometry.json")
    _assert_json_matches(scratch / "out" / "layout.json",
                         CIRCUIT_LEVEL / "connectivity" / "out" / "layout.json")


def test_connectivity_key_numbers() -> None:
    # Retention le3 0.0554385 -> 0.0484173 and total error 7.128e-10 ->
    # 8.227e-10, as recorded in the shipped out/variants/key_numbers.json
    # (the variant columns are recomputed only by the slow test below); the
    # loader asserts the recorded values.
    scratch = _scratch("connectivity")
    _run(scratch / "assert_key_numbers.py", [], scratch, timeout=120)


def test_connectivity_key_numbers_ref_column() -> None:
    # The reference column of key_numbers.json equals the values in the
    # shipped dcheck_deltas references (summary.json + ring0.json), exactly.
    d = CIRCUIT_LEVEL / "connectivity"
    with tempfile.TemporaryDirectory() as td:
        out = _run(d / "build_key_numbers.py", ["--rtol", "0"], Path(td), timeout=120)
    assert "0 differences" in out, out[-2000:]


def test_connectivity_platform_gate() -> None:
    # Platform gate of the variant pipeline (variant_budget.py --spec ref
    # --quick, about 2 min): the unpatched trees reproduce the four
    # reference circuit md5s, every check-segment gate passes, and the
    # 7-round le3 retention (1e6 shots, seed 11) matches the reference
    # 0.0554385 up to cross-platform floating-point rounding.
    d = CIRCUIT_LEVEL / "connectivity"
    ref = json.loads((CIRCUIT_LEVEL / "dcheck_deltas" / "out" / "CATM3_Z"
                      / "summary.json").read_text())["stages"]["acc_r7"]["le3"]
    with tempfile.TemporaryDirectory() as td:
        _run(d / "variant_budget.py", ["--work", td, "--spec", "ref", "--quick"], Path(td), timeout=1800)
        s = json.loads((Path(td) / "ref" / "summary.json").read_text())
    assert s["pass"] is True, s.get("fail")
    md5 = {k: v["value"] for k, v in s["gates"].items() if k.startswith("md5_")}
    assert md5 == {"md5_clifft_r2": "130bdc1c2cc0b9d23eb6c4a725280d9b",
                   "md5_stim_r2": "a12d5d44ed7e21fa6fa76abd3d1f8500",
                   "md5_clifft_r7": "bc989b1759ac4dce598f1e5042eb85f1",
                   "md5_stim_r7": "508b1248057b66aee2fdd306fdb4cca0"}, md5
    le3 = s["stages"]["le3"]
    # Same draw stream, last-bit differences in the weighted sums.
    tol = dict(rel=1e-9, abs=1e-12)
    assert le3["acceptance"] == pytest.approx(ref["acceptance"], **tol), le3
    assert le3["se"] == pytest.approx(ref["se"], **tol), le3
    assert le3["conditional_error"] == pytest.approx(ref["cond_err"], **tol), le3


# ---------------------------------------------------------------- thm7_batched

THM7_A = [(7, 5, 4, 1), (13, 5, 3, 1), (13, 5, 3, 2), (13, 5, 4, 1),
          (13, 5, 4, 2), (13, 5, 5, 1), (13, 5, 5, 2)]
THM7_CHECK_CASES = ["13 5 2 2", "13 5 3 2", "13 5 3 1", "13 5 4 3",
                    "13 5 8 2", "7 3 2 2", "7 3 3 1", "7 3 4 3", "7 5 3 2",
                    "7 2 5 3", "9 2 3 2", "11 3 2 4", "3 2 2 1", "3 3 4 2"]


@pytest.mark.parametrize("m,l1,l2,k", THM7_A)
def test_thm7_a_algebra(m: int, l1: int, l2: int, k: int) -> None:
    # Transposed-grid algebra: ring logic 4*l1*l2, rank S = dim I =
    # (m-1)*l1*l2 two independent ways, S = Z(G).
    scratch = _scratch("thm7_batched")
    _run(scratch / "a_algebra.py", [str(m), str(l1), str(l2), str(k)],
         scratch, timeout=300)
    _assert_json_matches(scratch / "out" / f"a_algebra_m{m}_l{l1}{l2}_k{k}.json",
                         CIRCUIT_LEVEL / "thm7_batched" / "out"
                         / f"a_algebra_m{m}_l{l1}{l2}_k{k}.json")


@pytest.mark.parametrize("m,l1,l2,k,shots", [(13, 5, 4, 2, 50), (7, 5, 4, 1, 200)])
def test_thm7_f_logic(m: int, l1: int, l2: int, k: int, shots: int) -> None:
    # Noiseless stim logic check: Bell correlations survive the switch and
    # the independent first-layer detectors per type equal rank S.
    scratch = _scratch("thm7_batched")
    _run(scratch / "f_logic.py", [str(m), str(l1), str(l2), str(k), str(shots)],
         scratch, timeout=300)
    _assert_json_matches(scratch / "out" / f"f_logic_m{m}_l{l1}{l2}_k{k}_s{shots}.json",
                         CIRCUIT_LEVEL / "thm7_batched" / "out"
                         / f"f_logic_m{m}_l{l1}{l2}_k{k}_s{shots}.json")


def test_thm7_c_test8() -> None:
    # m=13, no realignment (k=1): an undetectable harmful weight-8 error
    # exists (SE_zero True, Pi_nonzero True); k=2 detects it.
    scratch = _scratch("thm7_batched")
    _run(scratch / "c_test8.py", [], scratch, timeout=300)
    _assert_json_matches(scratch / "out" / "c_test8.json",
                         CIRCUIT_LEVEL / "thm7_batched" / "out" / "c_test8.json")


def test_thm7_check_all_cases() -> None:
    # Thm 7(ii) numerical check over the full 14-case set (3 seeds, both
    # Pauli-frame correction modes): n = 4*l1*l2*m, lam = 4*l1*l2,
    # dim I = (m-1)*l1*l2, with the negative control.
    scratch = _scratch("thm7_batched")
    for args in THM7_CHECK_CASES:
        _run(scratch / "check.py", [*args.split(), "3"], scratch, timeout=300)


# ---------------------------------------------------------------- mirror_orientation


def test_mirror_orientation_table() -> None:
    # Mirror orientation on half 1, l=3..6: dim I_1 = 6, d_switch = 2
    # (weight-2 counts 42/84/140/210, example pair (0,7)); the same
    # orientation rows cross-check dim I = 3l.
    scratch = _scratch("mirror_orientation")
    _run(scratch / "switch_distance_code_level.py", [], scratch, timeout=120)
    _assert_matches((scratch / "out" / "switch_distance_code_level.txt")
                    .read_text(encoding="utf-8"),
                    CIRCUIT_LEVEL / "mirror_orientation" / "out"
                    / "switch_distance_code_level.txt")


# ---------------------------------------------------------------- volume


def test_volume_stage1_live() -> None:
    # Per-round live qubits 13/14/15/15, 51 layers, L1 = 594.3
    # qubit-layers per attempt and 880 per kept state under the paper's
    # arrival constants.
    scratch = _scratch("volume")
    _run(scratch / "count_stage1_live.py", [], scratch, timeout=300)


def test_volume_megaquop() -> None:
    # 84 qubits x 12 layers x (1 + 2*kappa_h) = 2318 qubit-layers per
    # shot (kappa_h = 0.64978 from the shipped route-1 batch), V_T ~ 2.5e3
    # (2497).
    scratch = _scratch("volume")
    _run(scratch / "megaquop_volume.py", [], scratch, timeout=300)


def test_volume_resample_arrival() -> None:
    # Fixed-seed 2e6-shot detector-event resample of the double-check
    # arrival fractions: s_25 and s_33 asserted within 3 sigma of the
    # reference constants 0.84840/0.81136; the shipped reference run records
    # s_25 = 0.848820. The test pins the seed and reference constants and
    # allows 5 sigma because the sampler stream is not bitwise identical
    # across platforms.
    scratch = _scratch("volume")
    _run(scratch / "resample_arrival.py", ["2000000"], scratch, timeout=600)
    _assert_volume_matches(scratch / "out" / "resample_arrival.json",
                           CIRCUIT_LEVEL / "volume" / "out" / "resample_arrival.json")


# ---------------------------------------------------------------- heavy
# The full enumerations and the 1e6-shot retention are gated behind
# CIRCUIT_LEVEL_SLOW=1 (the same convention switching/tests uses with
# SWITCHING_SLOW); the fast suite runs everything else.

import os

_slow = pytest.mark.skipif(not os.environ.get("CIRCUIT_LEVEL_SLOW"),
                           reason="heavy; set CIRCUIT_LEVEL_SLOW=1 to run")


@_slow
def test_flag30_full_pipeline() -> None:
    # Full flag30 acceptance: weight-2/3 exact on both segments, the
    # 1e6-shot retention (le3 0.03841...), then dZbar and weight 4
    # (magic distance 4, Delta_4 ~ 1.825e-10). About 90 min.
    d = CIRCUIT_LEVEL / "flag30"
    with tempfile.TemporaryDirectory() as td:
        _run(d / "val_f.py", ["--out", str(td)], d, timeout=14400)
        _run(d / "val_f.py", ["--out", str(td), "--opt"], d, timeout=14400)
        summary = json.loads((Path(td) / "summary.json").read_text())
    assert summary["pass"] is True, summary.get("fail")


@pytest.fixture(scope="module")
def _deltas_full(tmp_path_factory) -> Path:
    """One full run_deltas.py run shared by the two heavy dcheck_deltas tests."""
    d = CIRCUIT_LEVEL / "dcheck_deltas"
    out = tmp_path_factory.mktemp("dcheck_deltas_full")
    _run(d / "run_deltas.py", ["--out", str(out)], d, timeout=21600)
    return out


@pytest.mark.slow
@_slow
def test_dcheck_deltas_full(_deltas_full: Path) -> None:
    # Full baseline budget: Delta_4 = 1.6983e-10 (3,509,317 malignant),
    # dZbar w1 = 0 / w2 = 4.7288e-10 / w3 = 5.651e-11 / w4 = 3.812e-12
    # (ring 0 x 10), combined Delta_3 + Delta_4 + dZbar = 7.128e-10. About
    # 3-4 h; <= 2.5 GB except the weight-4 dZbar ring (~3.4 GB).
    summary = json.loads((_deltas_full / "summary.json").read_text())
    assert summary["pass"] is True, summary.get("fail")


@pytest.mark.slow
@_slow
def test_dcheck_zbar4_ring0_recompute(_deltas_full: Path) -> None:
    # The weight-4 dZbar ring 0 recomputed by zbar4.py inside the full run
    # equals the shipped ring0.json (every field except timing, memory and
    # the script md5; integers and floats exactly).
    got = json.loads((_deltas_full / "res" / "zbar4_full_parts" / "ring0.json").read_text())
    ref = json.loads((CIRCUIT_LEVEL / "dcheck_deltas" / "out" / "CATM3_Z"
                      / "zbar4_full_parts" / "ring0.json").read_text())
    for rec in (got, ref):
        rec.pop("script_md5")
    assert _strip_volatile(got) == _strip_volatile(ref)


@pytest.mark.slow
@_slow
def test_connectivity_variants_recompute(tmp_path) -> None:
    # The G1 (comb:col:2:3) and G2 (comb:col:0:3:king) columns of
    # key_numbers.json recomputed from scratch by variant_budget.py (full
    # verify, weight 4, dZbar weights 1-3 and the weight-4 ring 0) and
    # compared with the shipped json: integers and dicts exactly, floats to
    # 1e-9 relative (the shipped columns come from a run on another
    # platform). About 2 h per variant, <= 3.4 GB.
    d = CIRCUIT_LEVEL / "connectivity"
    _run(d / "variant_budget.py", ["--work", str(tmp_path), "--spec", "comb:col:2:3",
                                   "--spec", "comb:col:0:3:king"], tmp_path, timeout=28800)
    out = _run(d / "build_key_numbers.py", ["--work", str(tmp_path), "--cols", "ref,G1,G2"],
               tmp_path, timeout=120)
    assert "0 differences" in out, out[-2000:]


# ---------------------------------------------------------------- algebra_extras


def test_theta_inverses() -> None:
    # theta*theta^+ = 1+sigma exactly for m=7 (y^2+y^5) and m=13 (the
    # 8-term polynomial); = 1 in R/(sigma).
    scratch = _scratch("algebra_extras")
    _run(scratch / "theta_inverses.py", [], scratch, timeout=120)


def test_worked_example_l3() -> None:
    # The paper's worked example l=3, m=7, h=(1,1,0): c_(0,1) and c_(1,0)
    # re-derived, and the read-back a_0* c_(0,1) + a_1 c_(1,0) = theta h_1
    # (iota^+ iota h = (1+Sigma) h).
    scratch = _scratch("algebra_extras")
    stdout = _run(scratch / "worked_example_l3.py", [], scratch, timeout=120)
    assert "a_0* c_(0,1) + a_1 c_(1,0) = y^2+y^3+y^4+y^5 = theta h_1" in stdout
