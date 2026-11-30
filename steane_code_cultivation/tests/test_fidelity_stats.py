# -*- coding: utf-8 -*-
"""Unit tests for fidelity_stats: dual-convention formulas and Wilson intervals against known values."""
import math

import fidelity_stats as stats


def test_keep_stats_conventions():
    shots, discards = 2_000_000_000, 566_800_000
    passed = shots - discards
    s = stats.keep_stats(shots, discards)
    assert s["passed"] == passed
    assert math.isclose(s["keep_rate_raw"], passed / shots)
    assert math.isclose(s["attempts_raw"], shots / passed)
    # Laplace: the attempts-per-kept-shot convention of Fig. 14 of arXiv:2409.17595
    # (Gidney, Shutty and Jones, magic state cultivation)
    assert math.isclose(s["attempts_laplace"], (shots + 1) / (passed + 1))


def test_wilson_known_values():
    # standard Wilson 95% interval for 5/100 (z=1.95996...)
    lo, hi = stats.wilson_interval(5, 100)
    assert abs(lo - 0.021543) < 1e-5 and abs(hi - 0.111759) < 1e-5
    # 0 errors still yields a non-zero upper bound (~(z²/n)/(1+z²/n))
    lo0, hi0 = stats.wilson_interval(0, 1_000_000)
    assert lo0 == 0.0 and 0 < hi0 < 1e-5


def test_kept_error_stats():
    s = stats.kept_error_stats(passed=200_000_000, logical_errors=130)
    assert math.isclose(s["kept_err"], 130 / 200_000_000)
    assert s["kept_err_wilson95_lo"] < s["kept_err"] < s["kept_err_wilson95_hi"]
