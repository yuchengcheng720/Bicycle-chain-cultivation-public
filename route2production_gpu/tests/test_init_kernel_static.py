# -*- coding: utf-8 -*-
"""Static assertion tests on the init kernel of relay_sched: only the fp32-message instance rs_init_kernel<1>
exists; the int8-message instance rs_init_kernel<0> is never instantiated.
Run (from the repository root): python -m pytest route2production_gpu/tests/test_init_kernel_static.py -q
Assertions: no instantiation of rs_init_kernel<0> anywhere (source-level grep + symbol-level cuobjdump of the built artifact).
"""
from __future__ import annotations

import re
import sys
import shutil
import subprocess
from pathlib import Path

import pytest

from route2production_gpu import _paths

KERNEL = _paths.PKG_ROOT / "kernels" / "relay_sched" / "kernel.cu"
LAUNCH_RE = re.compile(r"rs_init_kernel<\s*\w+\s*><<<")
# mangling: rs_init_kernel<int N> -> _Z14rs_init_kernelILi{N}EE... (Itanium ABI; cuda compile follows the same rule)
MANGLED_0 = "_Z14rs_init_kernelILi0E"
MANGLED_1 = "_Z14rs_init_kernelILi1E"


def test_init_kernel_source_no_instantiation_of_0():
    """Source level: the template definition stays template <int MSG_FP>; no <0> instantiation; the launcher launches only <1>."""
    text = KERNEL.read_text(encoding="utf-8")
    assert "template <int MSG_FP>" in text, "template definition form lost (template <int MSG_FP>)"
    assert "__global__ void rs_init_kernel(" in text, "rs_init_kernel definition lost"
    assert "rs_init_kernel<0>" not in text, "an rs_init_kernel<0> instantiation appeared in the source"
    launches = LAUNCH_RE.findall(text)
    assert launches == ["rs_init_kernel<1><<<"], f"launcher launch form changed: {launches} (only <1> is allowed)"


def test_init_kernel_symbol_table_no_instantiation_of_0():
    """Symbol level: the most recently built relay_sched_native.so is asserted via cuobjdump to contain no <0> instantiation and exactly the <1> instantiation."""
    sos = sorted(_paths.PKG_ROOT.glob("_build/**/relay_sched_native.so"), key=lambda p: p.stat().st_mtime)
    if not sos:
        pytest.skip("no built relay_sched_native.so (_build); rerun the symbol-level assertions after building")
    cuobjdump = shutil.which("cuobjdump") or (Path(sys.executable).parent / "cuobjdump").exists() and str(Path(sys.executable).parent / "cuobjdump")
    if not cuobjdump:
        pytest.skip("cuobjdump not on PATH")
    out = subprocess.run([cuobjdump, "-symbols", str(sos[-1])],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    syms = out.stdout
    assert MANGLED_0 not in syms, "the symbol table contains an rs_init_kernel<0> instantiation (_Z...ILi0E)"
    assert MANGLED_1 in syms, "the symbol table lacks the rs_init_kernel<1> instantiation (production launch artifact missing?)"
