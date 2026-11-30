# -*- coding: utf-8 -*-
"""Gate: byte-level comparison of circuit construction (three styles x noiseless/noisy, six baselines).

Criterion: the circuit text generated here is byte-identical to the baseline .stim files in tests/baseline/
(after line-ending normalization -- the baselines were written in Windows text mode). The baselines must not
be modified; if a version combination breaks them, stop and investigate instead of hand-editing them.
The module default is zflag + compact, so this gate passes double + gen explicitly (LEGACY_CHECK / LEGACY_SCHEDULE).
"""
from pathlib import Path

import pytest

from conftest import BASELINE_DIR, BASELINE_STEMS, INJECT_STYLES, LEGACY
import injection_circuit as circuits


def _baseline_bytes(stem: str, suffix: str) -> bytes:
    path = Path(BASELINE_DIR) / f"{stem}{suffix}.stim"
    assert path.exists(), f"baseline missing: {path}"
    return circuits.normalize_eol(path.read_bytes())


@pytest.mark.parametrize("style", INJECT_STYLES)
def test_noiseless_byte_identical(style):
    circuit = circuits.make_cultivation_circuit(inject_style=style, **LEGACY)
    mine = circuits.circuit_text(circuit).encode("utf-8")
    assert mine == _baseline_bytes(BASELINE_STEMS[style], ""), (
        f"{style} noiseless circuit differs from baseline (stim {__import__('stim').__version__})"
    )


@pytest.mark.parametrize("style", INJECT_STYLES)
def test_noisy_byte_identical(style):
    noiseless = circuits.make_cultivation_circuit(inject_style=style, **LEGACY)
    noisy = circuits.make_noisy_circuit(noiseless, p=1e-3)
    mine = circuits.circuit_text(noisy).encode("utf-8")
    assert mine == _baseline_bytes(BASELINE_STEMS[style], "_noisy"), (
        f"{style} noisy circuit differs from baseline (noise recipe or stim version drift)"
    )
