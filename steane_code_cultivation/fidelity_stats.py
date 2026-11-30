# -*- coding: utf-8 -*-
"""Statistical conventions: dual keep/attempts conventions + the Wilson confidence interval for
kept_err.

Conventions:
- keep_rate_raw     = passed / shots (raw postselection pass rate)
- attempts_raw      = shots / passed = 1 / keep_rate_raw
- attempts_laplace  = (shots + 1) / (passed + 1)   <- the attempts-per-kept-shot convention of Fig. 14 of
  Gidney, Shutty and Jones, "Magic state cultivation", arXiv:2409.17595
  (i.e. (shots+1)/(shots−discards+1); expected attempts per kept shot, the pure postselection cost;
  "kept" does not distinguish error-free from faulty survivors). Reports must state which one is used.
- kept_err          = logical_errors / passed (logical error rate among survivors);
  a rare-event statistic, reported with a Wilson binomial confidence interval.
"""
import math

_Z95 = 1.959963984540054  # two-sided 95% normal quantile


def keep_stats(shots: int, discards: int) -> dict:
    passed = shots - discards
    if passed < 0:
        raise ValueError(f"discards={discards} > shots={shots}")
    keep = passed / shots
    return {
        "shots": shots,
        "discards": discards,
        "passed": passed,
        "keep_rate_raw": keep,
        "attempts_raw": shots / passed if passed > 0 else math.inf,
        "attempts_laplace": (shots + 1) / (passed + 1),
    }


def wilson_interval(errors: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """Wilson score interval (binomial proportion; returns (0, 1) for n=0)."""
    if n == 0:
        return (0.0, 1.0)
    phat = errors / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    lo = 0.0 if errors == 0 else max(0.0, (center - margin) / denom)
    return (lo, min(1.0, (center + margin) / denom))


def kept_error_stats(passed: int, logical_errors: int) -> dict:
    if logical_errors > passed:
        raise ValueError(f"errors={logical_errors} > passed={passed}")
    lo, hi = wilson_interval(logical_errors, passed)
    return {
        "passed": passed,
        "logical_errors": logical_errors,
        "kept_err": logical_errors / passed if passed > 0 else math.nan,
        "kept_err_wilson95_lo": lo,
        "kept_err_wilson95_hi": hi,
    }


def summarize(outcome) -> dict:
    """RunOutcome -> merged statistics dict (all convention fields included, ready to be written
    straight out as stats.json)."""
    return {
        **keep_stats(outcome.shots, outcome.discards),
        **kept_error_stats(outcome.passed_shots, outcome.logical_errors),
        "observable_ones": outcome.observable_ones,
        "seconds": outcome.seconds,
        "seed": outcome.seed,
        "batch_policy": dict(outcome.batch_policy),
    }
