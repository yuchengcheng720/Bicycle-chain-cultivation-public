# -*- coding: utf-8 -*-
"""Gate: 5000-shot noisy smoke test -- keep-rate magnitude aligned with the baseline.

Criterion: conclusions are drawn only about the keep rate (window ±0.03, ~4.7σ at 5000 shots);
kept_err is a rare event of order 1e-7, and small samples must not be used to draw conclusions
about it (0 error events expected).
"""
import pytest

import injection_circuit as circuits
import postselection_mask as postselect
import clifft_simulator as simulate
import exact_t_mode as tmode
from conftest import LEGACY

SHOTS = 5000
KEEP_EXPECT = {"bell": 0.7163, "unitary": 0.6867}  # baseline values from 2e8 shots (circuit double + gen, explicit LEGACY)
TOL = 0.03


@pytest.mark.parametrize("style", ["bell", "unitary"])
@pytest.mark.parametrize("mode", ["S", "T"])
def test_noisy_smoke_keep_rate(style, mode):
    seed = 20260920 + ["bell", "unitary"].index(style) * 2 + (mode == "T")
    noiseless = circuits.make_cultivation_circuit(inject_style=style, **LEGACY)
    noisy = circuits.make_noisy_circuit(noiseless, p=1e-3)
    s_text = circuits.circuit_text(noisy)
    text = tmode.to_t_mode_text(s_text) if mode == "T" else s_text
    mask = postselect.full_postselection_mask(noisy)
    prog = simulate.compile_program(text, mask)
    outcome = simulate.run_survivors(prog, shots=SHOTS, seed=seed)
    keep = outcome.passed_shots / SHOTS
    assert abs(keep - KEEP_EXPECT[style]) < TOL, (
        f"{style}/{mode}: keep={keep:.4f} deviates from baseline {KEEP_EXPECT[style]} (±{TOL})"
    )
    # 0 to a few logical errors are allowed among survivors, but not en masse (kept_err baseline ~1e-6; ~0.005 expected events at 5000 shots)
    assert outcome.logical_errors <= 2
