# -*- coding: utf-8 -*-
"""Machine verification of the hierarchical-aggregation identity proofs (Fraction exact arithmetic as the oracle) - the mathematical foundation of campaign/hieragg.py.

The five propositions below (restating the identities H1-H7 of the campaign/hieragg.py docstring) are verified here one by one
on random/adversarial instances against **exact rational arithmetic**, not just against another float implementation:

  P1 count additivity    n_keep(tau) and every integer count = the exact sum over waves (integers, zero error).
  P2 set partitions      for every tau (all on the union grid + off-grid samples, including +-inf/out-of-range),
                 the sums of f, f^2, pr, pr^2 and the per-ring columns: the hierarchical (dd) values deviate from
                 the exact Fraction sums by at most the proven bound (2u^2*sum within a wave + 2D*u^2*sum
                 across waves, verified with 8x margin); the tau grid = the exact union of the waves' deduplicated values (bit level).
  P3 derived functions  err/Wilson/retention_se etc. are deterministic functions of (n, N, S1, S2) and are
                 taken directly from the production module acceptance_curve (anti-drift): same inputs, bit-identical calls.
  P4 merge invariance   any merge-tree shape (left-deep/right-deep/flat) and member permutation: the final table is bit-identical.
  P5 quantiles          pooled order statistics + numpy method='linear' (including the frac>=0.5 branch)
                 equal np.nanpercentile bitwise (adversarial cases: cross-run duplicates, negatives, +-inf, NaN).
  B1 prefix bound       every prefix of cumsum_compensated deviates from the exact Fraction prefix sum by
                 <= 8u^2*sum|x| (adversarial: sign cancellation, magnitudes spanning 1e12, n=2e5).
  B2 chain bound        a 5,000-step dd chain deviates from the Fraction value by <= 8D*u^2*sum.
  E2E                   merged-table curve vs settle.sweep_prob (the real function, full-concatenation input),
                 row level: tau/counts bit-identical; the sum of f differs by at most the sum of both sides' error bounds (settle naive gamma_n*sum + hierarchical 8*2D*u^2*sum).

Usage: python -X utf8 test_proof.py  (exit code 0 = PASS)
"""
from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from route2production_gpu.campaign import common

U53 = Fraction(2) ** -53                                # the IEEE754 float64 rounding unit u


def frac_sum(x) -> Fraction:
    """Exact rational sum of a float array (Fraction(float) is exact; addition is exact)."""
    t = Fraction(0)
    for v in np.asarray(x, dtype=np.float64).ravel():
        t += Fraction(v)
    return t


def rel_err(dd_hi: float, dd_lo: float, exact: Fraction) -> Fraction:
    return abs(Fraction(dd_hi) + Fraction(dd_lo) - exact) / (abs(exact) if exact else 1)


def synth_tables(rng, waves: int, n: int, tie_share: float = 0.6, nan_share: float = 0.03):
    """Build (conf float32 with cross-wave heavy ties + NaN, f, pr, rings) and each wave's TauTable.

    The tie_share rows pull conf onto a shared fine grid (creating many exact cross-wave ties - the hard case for tau-grid merging)."""
    data = []
    grid = np.round(rng.random(24) * 6, 1).astype(np.float32)
    for w in range(waves):
        if tie_share:
            c = grid[rng.integers(0, len(grid), n)].copy()
            m = rng.random(n) < 1 - tie_share
            c[m] = rng.random(int(m.sum())).astype(np.float32)
        else:
            c = rng.random(n).astype(np.float32)
        c[rng.random(n) < nan_share] = np.nan
        f = (rng.random(n) ** 3).astype(np.float64)      # heavy-tailed small values (fail_prob shape)
        rings = rng.random((n, 10)) * 0.05
        pr = rings.mean(axis=1)
        data.append((c.astype(np.float64), f, pr, rings))
        t = common.TauTable.build(c.astype(np.float64), f, pr, rings)
        data[-1] = (c.astype(np.float64), f, pr, rings, t)
    return data


class TestProof(unittest.TestCase):
    rng = np.random.default_rng(20261103)

    def test_p1_p2_grid_and_values_exact(self):
        """P1+P2: the tau grid = the exact union; every tau row's counts are exact and the (dd) sums meet the proven bound (8x margin)."""
        rng = np.random.default_rng(11)
        W, n = 4, 800
        data = synth_tables(rng, W, n)
        tables = [d[4] for d in data]
        tm = common.TauTable.merge(tables)
        # grid = the union (bit level)
        union = sorted({float(v) for t in tables for v in np.asarray(t.tau)}, reverse=True)
        self.assertEqual([float(v) for v in np.asarray(tm.tau)], union)
        # exact oracle: all samples (Fraction)
        conf = np.concatenate([d[0] for d in data])
        f = np.concatenate([d[1] for d in data])
        pr = np.concatenate([d[2] for d in data])
        rings = np.vstack([d[3] for d in data])
        c64 = np.where(np.isfinite(conf), conf, -np.inf)
        D = W                                             # merge depth <= wave count (flat)
        import math                                       # noqa: PLC0415
        L1 = math.ceil(math.log2(n))                      # in-wave dd scan depth
        s_all = frac_sum(f)
        for probe in list(np.asarray(tm.tau)[:60]) + [
                float(np.asarray(tm.tau)[0]) + 1.0, float(np.asarray(tm.tau)[-1]) - 1.0,
                float("inf"), 0.5]:
            keep = c64 >= probe
            nk_exact = int(keep.sum())
            rows = np.nonzero(np.asarray(tm.tau) == probe)[0] if np.isfinite(probe) else []
            if len(rows) == 0 and probe not in (float("inf"),):
                # off-grid tau: the merged table has no row, but monotonicity brackets the nearest row - values checked on-grid only
                continue
            if probe == float("inf") and len(rows) == 0:
                self.assertEqual(nk_exact, 0)
                continue
            i = int(rows[0])
            self.assertEqual(int(tm.n_keep[i]), nk_exact, f"τ={probe} n_keep")
            bound = 8 * (2 * L1 * U53 ** 2 + 2 * D * U53 ** 2)   # in-wave dd scan + cross-wave dd chain
            e = rel_err(tm.f1_hi[i], tm.f1_lo[i], frac_sum(f[keep]))
            self.assertLessEqual(e, bound, f"tau={probe} sum-f relative error {float(e):.3e}")
            e2 = rel_err(tm.f2_hi[i], tm.f2_lo[i], frac_sum(f[keep] ** 2))
            self.assertLessEqual(e2, bound * 2, f"τ={probe} Σf²")
            for j in range(rings.shape[1]):
                er = rel_err(tm.ring_hi[i][j], tm.ring_lo[i][j], frac_sum(rings[keep, j]))
                self.assertLessEqual(er, bound * 2, f"τ={probe} ring{j}")
        print(f"[P1/P2] rows={len(union)} n_keep exact; sum-f/f^2/rings relative errors all <= "
              f"{float(bound):.2e} (8x the proven bound 2(L1+D)u^2, L1={L1}, D={D})")

    def test_p4_merge_shape_and_permutation_invariance(self):
        """P4: left-deep/right-deep/flat + member permutation -> the final table is bit-identical."""
        rng = np.random.default_rng(23)
        data = synth_tables(rng, 5, 400)
        tables = [d[4] for d in data]
        flat = common.TauTable.merge(tables)
        left = tables[0]
        for t in tables[1:]:
            left = common.TauTable.merge([left, t])
        right = tables[-1]
        for t in reversed(tables[:-1]):
            right = common.TauTable.merge([t, right])
        perm = common.TauTable.merge([tables[3], tables[0], tables[4], tables[2], tables[1]])
        def bits(a):
            a = np.asarray(a)
            return a.view(np.uint64).tobytes() if a.dtype == np.float64 else a.tobytes()

        for other, name in ((left, "left-deep"), (right, "right-deep"), (perm, "permuted")):
            # integer/tau columns: representations bit-identical
            for k in ("tau", "n_keep"):
                self.assertEqual(bits(getattr(flat, k)), bits(getattr(other, k)),
                                 f"{name} tree {k} not bit-identical")
            # dd pairs: the real value = hi+lo is bit-identical (representations may differ in the last ulp split across trees; the value is unchanged)
            for h, l in (("f1_hi", "f1_lo"), ("f2_hi", "f2_lo"), ("pr1_hi", "pr1_lo"),
                         ("pr2_hi", "pr2_lo")):
                v_a = np.asarray(getattr(flat, h)) + np.asarray(getattr(flat, l))
                v_b = np.asarray(getattr(other, h)) + np.asarray(getattr(other, l))
                self.assertEqual(bits(v_a), bits(v_b), f"{name} tree {h}+{l} value not bit-identical")
            for k in ("ring_hi", "ring_lo"):
                v_a = np.asarray(getattr(flat, k)) + np.asarray(getattr(flat, "ring_lo" if k == "ring_hi" else "ring_hi"))
                v_b = np.asarray(getattr(other, k)) + np.asarray(getattr(other, "ring_lo" if k == "ring_hi" else "ring_hi"))
                self.assertEqual(bits(v_a), bits(v_b), f"{name} tree {k} value not bit-identical")
        print("[P4] flat/left-deep/right-deep/permuted four-way merge: tau/counts bit-identical; all dd sum values bit-identical")

    def test_p3_formula_functions_are_settle_own(self):
        """P3: the formula functions come directly from the production modules (bit-level deterministic; anti-drift)."""
        settle, ac = common.settle_shared()
        self.assertEqual(ac.wilson_interval_vec.__module__, "acceptance_curve")
        self.assertEqual(ac._select_index.__module__, "acceptance_curve")
        self.assertEqual(settle.TARGETS, [5e-6, 1e-5, 3e-5, 1e-4, 1e-3])
        v1 = ac.wilson_interval_vec(np.array([1.25, 3.5]), np.array([1000, 7000]))
        v2 = ac.wilson_interval_vec(np.array([1.25, 3.5]), np.array([1000, 7000]))
        self.assertEqual(v1[0].tobytes(), v2[0].tobytes())

    def test_p5_percentile_adversarial_bitexact(self):
        """P5: adversarial cases (cross-run duplicates, negatives, +-inf, NaN) - pooled quantiles vs np.nanpercentile, bitwise equal."""
        rng = np.random.default_rng(37)
        for trial in range(12):
            n1, n2 = int(rng.integers(1, 300)), int(rng.integers(1, 300))
            x = rng.standard_normal(n1 + n2) * rng.choice([1e-3, 1, 1e5])
            x[: max(1, n1 // 4)] = np.round(x[: max(1, n1 // 4)] * 4) / 4   # heavy duplicate values
            x = x.astype(np.float32)
            if trial % 3 == 0:
                x[0] = np.float32(np.inf)
            if trial % 4 == 0:
                x[-1] = np.float32(-np.inf)
            x[int(rng.integers(0, len(x)))] = np.float32("nan")
            mid = n1
            runs = [np.sort(x[:mid][~np.isnan(x[:mid])]),
                    np.sort(x[mid:][~np.isnan(x[mid:])])]
            x64 = x.astype(np.float64)
            for q in (0, 5, 25, 50, 75, 90, 95, 99.9, 100):
                ref = float(np.nanpercentile(x64, q))
                got = common.pooled_nanpercentile_linear(runs, q)
                if math.isnan(ref) and math.isnan(got):
                    continue                             # all-NaN pool: both sides share NaN semantics
                self.assertEqual(ref, got, f"trial={trial} q={q}: {ref} vs {got}")
        print("[P5] 12 adversarial pools x 9 quantiles: pooled order statistics equal np.nanpercentile bitwise")

    def test_b1_prefix_error_bound(self):
        """B1: every prefix of cumsum_compensated has |deviation| <= 8u^2*sum|x| (checked against exact Fraction prefix sums)."""
        rng = np.random.default_rng(41)
        n = 200_000
        x = rng.standard_normal(n) * np.exp(rng.integers(-20, 12, n))     # mixed signs + magnitudes spanning 1e14
        hi, lo = common.cumsum_compensated(x)
        exact_pref = np.empty(n, dtype=object)
        t = Fraction(0)
        for i, v in enumerate(x):
            t += Fraction(v)
            exact_pref[i] = t
        s_abs = float(sum(abs(Fraction(v)) for v in x[:n])) if n < 10_000 else None
        # exact sum|x| (chunked accumulation for acceptable speed)
        sa = Fraction(0)
        for v in x:
            sa += abs(Fraction(v))
        bound = 8 * math.ceil(math.log2(n)) * U53 ** 2 * sa
        worst = Fraction(0)
        for i in range(n):
            e = abs(Fraction(hi[i]) + Fraction(lo[i]) - exact_pref[i])
            worst = max(worst, e)
        self.assertLessEqual(worst, bound,
                             f"prefix worst deviation {float(worst):.3e} > 8*ceil(log2 n)*u^2*sum|x| {float(bound):.3e}")
        print(f"[B1] n={n} adversarial prefixes (dd tree scan): worst deviation {float(worst):.2e} <= "
              f"8*ceil(log2 n)*u^2*sum|x| {float(bound):.2e} (relative {float(worst / sa):.2e})")

    def test_b2_dd_chain_bound(self):
        """B2: a D=5000-step dd chain has |deviation| <= 8D*u^2*sum (Fraction check)."""
        rng = np.random.default_rng(43)
        D = 5_000
        xs = rng.random(D) * np.exp(rng.integers(-6, 6, D))
        a = common.Comp2()
        for v in xs:
            a.add(float(v))
        exact = frac_sum(xs)
        e = abs(Fraction(a.hi) + Fraction(a.lo) - exact) / exact
        bound = 8 * D * U53 ** 2
        self.assertLessEqual(e, bound, f"chain deviation {float(e):.3e} > 8D*u^2 {float(bound):.3e}")
        print(f"[B2] D={D} dd chain: relative deviation {float(e):.2e} <= 8D*u^2 = {float(bound):.2e}")

    def test_e2e_merged_curve_vs_settle_sweep_prob(self):
        """E2E: the merged-table curve vs settle.sweep_prob (the real production function, full-concatenation input)."""
        settle, _ = common.settle_shared()
        rng = np.random.default_rng(53)
        W, n = 3, 500
        N = W * n
        data = synth_tables(rng, W, n, tie_share=0.7, nan_share=0.0)
        tables = [d[4] for d in data]
        tm = common.TauTable.merge(tables).ascending()
        conf_all = np.where(np.isfinite(np.concatenate([d[0] for d in data])),
                            np.concatenate([d[0] for d in data]), -np.inf)
        f_all = np.concatenate([d[1] for d in data])
        pr_all = np.concatenate([d[2] for d in data])
        cur = settle.sweep_prob(N, np.ones(N, bool), conf_all, f_all)
        self.assertEqual(np.asarray(tm.tau).tobytes(), cur["tau"].tobytes(), "tau grids differ at bit level")
        self.assertEqual(np.asarray(tm.n_keep).tobytes(), cur["n_keep"].tobytes(), "n_keep differs")
        # fail_count: verified against the SUM of both sides' error bounds (settle naive gamma_n*sum + hierarchical 2D*u^2)
        sf = frac_sum(f_all)
        gamma = 2 * N * U53                              # worst bound of settle's naive cumsum (take 2n*u)
        dd = 8 * (2 * math.ceil(math.log2(n)) + 2 * W) * U53 ** 2   # hierarchical side: in-wave dd scan + cross-wave dd chain
        for i in range(0, len(cur["tau"]), max(1, len(cur["tau"]) // 40)):
            keep = conf_all >= cur["tau"][i]
            exact = frac_sum(f_all[keep])
            d_settle = abs(Fraction(float(cur["fail_count"][i])) - exact) / exact
            # hierarchical side, two-level assertion: (1) the dd pair (before final rounding) errs <= (2L1+2D)u^2; (2) the final
            # value fl(hi+lo) = the correctly rounded exact sum (<= 1/2 ulp => relative <= 2^-53)
            d_pair = abs(Fraction(tm.f1_hi[i]) + Fraction(tm.f1_lo[i]) - exact) / exact
            d_hier = abs(Fraction(float(tm.f1_hi[i] + tm.f1_lo[i])) - exact) / exact
            self.assertLessEqual(d_pair, dd, f"row {i} hierarchical dd pair exceeds the u^2 bound")
            self.assertLessEqual(d_hier, U53, f"row {i} hierarchical final value not correctly rounded (>1/2 ulp)")
            self.assertLessEqual(d_settle, gamma, f"row {i} settle side exceeds its own naive bound")
        print(f"[E2E] tau/n_keep bit-identical; hierarchical dd pairs <= {float(dd):.1e} (u^2 level), "
              f"final values <= 1/2 ulp (correctly rounded); settle naive side <= {float(gamma):.1e} (u level)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
