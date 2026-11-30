"""Pytest wrappers for the circuit-figure generators.

The generators draw the stage-1 and double-check circuits and assert their
structure while doing so; these tests only add "runs cleanly, writes the
expected .tex file into out/" on top. Runs happen in a scratch copy of the directory so
generated files never land in the repository. The stage-1 generator reads
the stage-1 formal batch data under data/stage1/ (manifest-pinned, shipped
with the repository); its test skips only if that directory is absent.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent           # .../verification/circuit_figures/tests
FIGURES = HERE.parent                             # .../verification/circuit_figures
REPO_ROOT = FIGURES.parents[1]                    # repository root
STAGE1_DATA = (REPO_ROOT / "data" / "stage1"
               / "unitary-T-zflag-compact-shots10000000000-formal-seed20261019")


def _run(script: Path, cwd: Path, timeout: int = 600) -> str:
    env = dict(os.environ, PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", env=env, timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"{script.name} exited {proc.returncode}\n--- stdout tail ---\n"
        f"{proc.stdout[-2000:]}\n--- stderr tail ---\n{proc.stderr[-2000:]}"
    )
    return proc.stdout


def _scratch() -> Path:
    root = Path(tempfile.mkdtemp(prefix="circuit_figures_"))
    dst = root / "verification" / "circuit_figures"
    dst.parent.mkdir(parents=True)
    shutil.copytree(FIGURES, dst, ignore=shutil.ignore_patterns("tests", "__pycache__", "out"))
    shutil.copytree(REPO_ROOT / "bc_algebra", root / "bc_algebra")
    shutil.copytree(REPO_ROOT / "switching", root / "switching",
                    ignore=shutil.ignore_patterns("__pycache__", "tests"))
    data = REPO_ROOT / "data"
    if data.is_dir():
        try:
            (root / "data").symlink_to(data, target_is_directory=True)
        except OSError:               # Windows without symlink privilege
            shutil.copytree(data, root / "data")
    return dst


@pytest.mark.skipif(not STAGE1_DATA.is_dir(),
                    reason="stage-1 formal batch data under data/stage1 is absent")
def test_gen_stage1_circuit() -> None:
    scratch = _scratch()
    _run(scratch / "gen_stage1_circuit.py", scratch)
    tex = scratch / "out" / "stage1_circuit.tex"
    assert tex.is_file(), f"gen_stage1_circuit.py did not write {tex}"


def test_gen_double_check_circuit() -> None:
    scratch = _scratch()
    _run(scratch / "gen_double_check_circuit.py", scratch)
    tex = scratch / "out" / "double_check_circuit.tex"
    assert tex.is_file(), f"gen_double_check_circuit.py did not write {tex}"
