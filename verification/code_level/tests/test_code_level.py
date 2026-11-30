"""Pytest wrappers for the code-level verification scripts.

Every test runs one shipped script and compares its output with the shipped
reference output through ``normalize_diff.py`` (wall-clock and memory fields
normalised on both sides; everything else byte-for-byte). Scripts that write
files next to themselves, and the appG scripts that refuse to overwrite an
existing output, run in a scratch copy of their directory; the scratch tree
mirrors the repository depth so parent-based module lookups still resolve,
with a fresh copy of ``bc_algebra`` placed at the scratch root.
``_SCRATCH_ROOTS`` keeps one scratch tree per session so the copy is made
once per directory, not once per test. The appD/A1 evidence scripts print
everything to stdout -- the shipped jsonl/log artifacts are the
captured stdout of the reference runs, and ``xcheck_stim.log``
archives two runs appended together -- so their tests compare stdout
directly and need no scratch.

See ``README.md`` in the directory above for what each script verifies and
its runtime. Nothing here is marked slow: the heaviest items
are appG/cert/theory_checks.py (about 5-6 minutes) and
appD/A2/verify/v2_lemma1_codewords.py (about 3 minutes).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent          # .../verification/code_level/tests
CODE_LEVEL = HERE.parent                         # .../verification/code_level
REPO_ROOT = CODE_LEVEL.parents[1]                # repository root
NORMALIZE = HERE / "normalize_diff.py"


def _normalized(text: str) -> list[str]:
    """Same normalisation normalize_diff.py applies (volatile fields)."""
    import re
    volatile = re.compile(
        r"^(EXIT \d+|TIME .*|Maximum resident|Average |Major \(|Minor \(|Voluntary |"
        r"Involuntary |Swaps: |File system |Socket m|Signals |Page size|Exit status|"
        r"wall [0-9.]+ s, maxRSS|peak_RSS_MB|peak RSS \(MB\):|Command exited with)")
    seconds = re.compile(r'"seconds":\s*[0-9.eE+-]+')
    elapsed = re.compile(r'"elapsed_s":\s*[0-9.eE+-]+')
    sec = re.compile(r'"sec":\s*[0-9.eE+-]+')
    out_field = re.compile(r'"out":\s*"[^"]*"')
    inline = re.compile(r", \d+(?:\.\d+)?s, ")
    witness = re.compile(r"witness support = \[[0-9, ]*\]")
    lines = []
    for line in text.splitlines():
        if volatile.match(line):
            continue
        line = seconds.sub('"seconds": <t>', line)
        line = elapsed.sub('"elapsed_s": <t>', line)
        line = sec.sub('"sec": <t>', line)
        line = out_field.sub('"out": "..."', line)
        line = inline.sub(", <t>s, ", line)
        lines.append(witness.sub("witness support = [...]", line))
    return lines

_SCRATCH_ROOTS: dict[str, Path] = {}

# Output files inside a scratch copy that must not survive the copy: the
# appG scripts refuse to overwrite an existing output file (the directory
# itself must stay -- the scripts write into it without creating it).
_SCRATCH_CLEAN: dict[str, list[str]] = {
    "appG/cert": ["out/theory_checks.json", "out/ff_inputs.json"],
    "appG/m7": ["out/m7_inputs.json"],
}


def _run(script: Path, args: list[str], cwd: Path, timeout: int = 600) -> str:
    # The scripts print UTF-8 diagnostics; Windows pipes default to the ANSI code page.
    env = dict(os.environ, PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", env=env, timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"{script.name} exited {proc.returncode}\n--- stdout tail ---\n"
        f"{proc.stdout[-2000:]}\n--- stderr tail ---\n{proc.stderr[-2000:]}"
    )
    return proc.stdout


def _scratch(rel: str) -> Path:
    """Scratch copy of ``CODE_LEVEL/rel`` at the same repository depth, with a
    copy of bc_algebra at the scratch root so parents[N]-based lookups that
    resolve to the repository root in the real tree resolve here too."""
    if rel not in _SCRATCH_ROOTS:
        root = Path(tempfile.mkdtemp(prefix="code_level_"))
        dst = root / "verification" / "code_level" / rel
        dst.parent.mkdir(parents=True)
        shutil.copytree(CODE_LEVEL / rel, dst)
        for victim in _SCRATCH_CLEAN.get(rel, []):
            target = dst / victim
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
        shutil.copytree(REPO_ROOT / "bc_algebra", root / "bc_algebra")
        _SCRATCH_ROOTS[rel] = root
    return _SCRATCH_ROOTS[rel] / "verification" / "code_level" / rel


def _assert_matches(produced: str, reference: Path, float_noise: float | None = None) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(produced)
        produced_path = fh.name
    extra = ["--float-noise", str(float_noise)] if float_noise is not None else []
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-I", str(NORMALIZE), *extra,
             produced_path, str(reference)],
            capture_output=True, text=True, encoding="utf-8",
        )
    finally:
        Path(produced_path).unlink(missing_ok=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


VERIFY_SCRIPTS = sorted(p.name for p in (CODE_LEVEL / "verify").glob("verify_*.py"))


@pytest.mark.parametrize("script", VERIFY_SCRIPTS)
def test_verify_script(script: str) -> None:
    # The verify_* scripts overwrite their own *_output.txt next to themselves
    # when run, so they execute in a scratch copy of the whole directory.
    scratch = _scratch("verify")
    stdout = _run(scratch / script, [], scratch)
    reference = CODE_LEVEL / "verify" / script.replace(".py", "_output.txt")
    if script == "verify_bb_codes.py":
        # Its reference is an archive assembled from several parameter runs;
        # the default (sanity) run must appear in it as a contiguous block.
        produced = _normalized(stdout)
        archive = _normalized(reference.read_text(encoding="utf-8"))
        joined, target = "\n".join(archive), "\n".join(produced)
        assert target and target in joined, (
            "sanity output is not a contiguous block of the archived reference")
        return
    # Its round-off diagnostics (~1e-15) depend on the BLAS summation order;
    # every larger number, including the 2.670e-01 control gap, stays exact.
    noise = 1e-12 if script == "verify_appendix_b_lemmas.py" else None
    _assert_matches(stdout, reference, float_noise=noise)
    regenerated = scratch / script.replace(".py", "_output.txt")
    if regenerated.exists():
        _assert_matches(regenerated.read_text(encoding="utf-8"), reference, float_noise=noise)


def test_appA_checks() -> None:
    d = CODE_LEVEL / "appA" / "verify"
    _assert_matches(_run(d / "verify_appA.py", [], d),
                    d / "verify_appA_output.txt")


def test_appB_checks() -> None:
    d = CODE_LEVEL / "appB" / "verify"
    _assert_matches(_run(d / "verify_appB.py", [], d, timeout=300),
                    d / "verify_appB_output.txt")


def test_appC_dimI1() -> None:
    d = CODE_LEVEL / "appC"
    _assert_matches(_run(d / "dimI1.py", [], d), d / "dimI1_output.txt")


A1_RUNS = [
    (["1", "2", "3", "4", "5", "6", "7", "8", "--examples", "3"], "run_l1_8.jsonl"),
    (["5", "--wmax", "5", "--examples", "2"], "run_l5_w5.jsonl"),
]
A1_LOG_RUNS = [
    (["structure.py"], "structure.log"),
    (["xcheck_logical.py"], "xcheck_logical.log"),
]


@pytest.mark.parametrize("args,artifact", A1_RUNS)
def test_appD_A1_enum(args: list[str], artifact: str) -> None:
    # The A1 scripts print their evidence to stdout; the shipped artifacts
    # are the captured stdout of the reference runs.
    d = CODE_LEVEL / "appD" / "A1"
    _assert_matches(_run(d / "enum_switch1.py", args, d), d / artifact)


def test_appD_A1_enum_I2() -> None:
    d = CODE_LEVEL / "appD" / "A1"
    _assert_matches(_run(d / "enum_I2.py", ["5", "3", "4", "6", "--wmax", "5"], d),
                    d / "run_I2.jsonl")


@pytest.mark.parametrize("args,artifact", A1_LOG_RUNS)
def test_appD_A1_logs(args: list[str], artifact: str) -> None:
    d = CODE_LEVEL / "appD" / "A1"
    _assert_matches(_run(d / args[0], args[1:], d), d / artifact)


def test_appD_A1_xcheck_stim() -> None:
    # The shipped log archives two runs (l=3 then l=5) appended by the shell.
    d = CODE_LEVEL / "appD" / "A1"
    produced = (_run(d / "xcheck_stim.py", ["3", "150"], d)
                + _run(d / "xcheck_stim.py", ["5", "150"], d))
    _assert_matches(produced, d / "xcheck_stim.log")


A2_SCRIPTS = ["v1_conventions", "v2_lemma1_codewords", "v3_lemma1_tableau",
              "v4_lemma2_dense", "v5_lemma2c_parity", "v6_compare"]


@pytest.mark.parametrize("name", A2_SCRIPTS)
def test_appD_A2(name: str) -> None:
    d = CODE_LEVEL / "appD" / "A2" / "verify"
    _assert_matches(_run(d / f"{name}.py", [], d, timeout=600), d / f"{name}.out")


def test_appG_cert_theory_checks() -> None:
    # Byte-exact except the "sec" runtime field, which goes through the
    # normaliser like every other timing.
    scratch = _scratch("appG/cert")
    _run(scratch / "theory_checks.py", [], scratch, timeout=900)
    _assert_matches((scratch / "out" / "theory_checks.json").read_text(encoding="utf-8"),
                    CODE_LEVEL / "appG" / "cert" / "out" / "theory_checks.json")


def test_appG_cert_ff_inputs() -> None:
    scratch = _scratch("appG/cert")
    _run(scratch / "ff_inputs.py", [], scratch)
    assert (scratch / "out" / "ff_inputs.json").read_bytes() == \
        (CODE_LEVEL / "appG" / "cert" / "out" / "ff_inputs.json").read_bytes()


def test_appG_m7_inputs() -> None:
    scratch = _scratch("appG/m7")
    _run(scratch / "m7_inputs.py", [], scratch)
    assert (scratch / "out" / "m7_inputs.json").read_bytes() == \
        (CODE_LEVEL / "appG" / "m7" / "out" / "m7_inputs.json").read_bytes()


def test_proof_checks_l30() -> None:
    scratch = _scratch("proof_checks")
    _run(scratch / "proof_checks.py", ["--lmax", "30", "--out", str(scratch / "out2.json")],
         scratch, timeout=900)
    _assert_matches((scratch / "out2.json").read_text(encoding="utf-8"),
                    CODE_LEVEL / "proof_checks" / "out" / "proof_checks_l30.json")


def test_negative_controls() -> None:
    scratch = _scratch("proof_checks")
    stdout = _run(scratch / "negative_controls.py", [], scratch, timeout=900)
    assert stdout.strip(), "negative controls produced no report"
