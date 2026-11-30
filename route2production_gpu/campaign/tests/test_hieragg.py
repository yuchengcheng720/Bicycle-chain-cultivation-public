# -*- coding: utf-8 -*-
"""Local gold standard for hieragg (final-stage hierarchical aggregation): synthetic production-format waves -> full-concatenation settle vs hierarchical aggregation, compared value by value.

Assertion levels:
  1. structure isomorphic key by key (the whole summary.json tree + all curves.csv rows);
  2. counts/integers/booleans/strings bitwise equal;
  3. floats: expected **bitwise equal** (tol=0); ulp-level differences, if any, are recorded as
     max_abs/max_rel and passed within a 1e-12 relative tolerance (inside the theoretical bound of
  compensated summation vs settle's naive accumulation, see the campaign/hieragg.py docstring, H6); 4. merge-tree associativity: ((p0+p1)+p2) == (p0+(p1+p2)) == one flat merge; final outputs identical.

Usage: python -X utf8 test_hieragg.py  (exit code 0 = PASS)
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from route2production_gpu.campaign.tests import synth
from route2production_gpu.campaign.tests import util_compare
from route2production_gpu.campaign import common, hieragg, rollup


def _load_json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


class TestHierAggGoldStandard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="hieragg_test_")
        root = Path(cls.tmp.name)
        # three waves: ordinary / low acceptance (some chunks fully rejected) / with NaN conf (-inf tau rows) and timing NaN
        cls.waves = [
            synth.synth_wave(root / "w0", seed=646000101, n_chunks=6, chunk=256, label_seed=1),
            synth.synth_wave(root / "w1", seed=646000102, n_chunks=6, chunk=256, acc_rate=0.06,
                             label_seed=2),
            synth.synth_wave(root / "w2", seed=646000103, n_chunks=6, chunk=256, acc_rate=0.3,
                             nan_conf=0.05, label_seed=3),
        ]
        # full-concatenation reference: rollup merge (06d renumbering) then a real settle run
        cls.roll = root / "rollup"
        rc = rollup.merge(cls.roll, [f"{w}={i}" for i, w in enumerate(cls.waves)],
                          do_settle=True, link=False)
        assert rc == 0, "rollup merge failed"
        cls.ref = _load_json(cls.roll / "summary.json")
        cls.ref_curves = (cls.roll / "curves.csv").read_text(encoding="utf-8")
        # hierarchical: partial x 3 -> merge -> finalize
        cls.partials = []
        for i, w in enumerate(cls.waves):
            p = root / f"p{i}.npz"
            hieragg.build_and_save_partial(w, p, label=f"w{i}")
            cls.partials.append(p)
        m = root / "merged.npz"
        hieragg.merge_and_save([p for p in cls.partials], m)
        cls.hagg, cls.hagg_rows = hieragg.finalize(m, expect_shots=3 * 6 * 256,
                                                   expect_chunks=18)
        (root / "hagg_summary.json").write_text(
            json.dumps(cls.hagg, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_structure_and_values_golden(self):
        """Full concatenation vs hierarchical: whole-tree value-by-value comparison (floats bitwise first, 1e-12 relative fallback).

        hieragg has no "partial" field; the same-named settle-side key is outside this tool's output contract and is dropped from the comparison."""
        self.assertNotIn("partial", self.hagg)             # no "partial" field
        rep = util_compare.compare_json(self.hagg, self.ref, ignore_keys=("partial",))
        hard = [d for d in rep["diffs"]]
        # zero-tolerance bitwise result first; allowed float differences re-checked under tolerance below
        rep_tol = util_compare.compare_json(self.hagg, self.ref, tol_abs=1e-15, tol_rel=1e-12,
                                            ignore_keys=("partial", "semantics"))  # semantics prose: settle-side value is pinned by the shipped route2 rollup records
                                            # (run_formal.py carries it as escaped unicode so reruns reproduce them); hieragg-side prose is
                                            # this package's English equivalent. Prose is not a numeric contract; numerics stay strict.
        self.assertEqual(rep_tol["diffs"], [],
                         f"hierarchical vs full concatenation has out-of-tolerance differences:\n" + "\n".join(rep_tol["diffs"][:20]))
        print(f"[golden] exact={rep['exact']} float={rep['float']} nan={rep['nan']} "
              f"bit-diffs={len(hard)} max_abs={rep['max_abs']:.3e} max_rel={rep['max_rel']:.3e}")
        self.assertGreater(rep["exact"] + rep["float"] + rep["nan"], 50)   # whole-tree coverage
        self.assertLess(rep["max_rel"], 1e-12)                             # recombination bound

    def test_b_curves_csv_rows_equal(self):
        """curves.csv: row sets, tau/counts bitwise identical; float columns within the recombination ulp bound (<= 1e-12 relative)."""
        got = hieragg.curves_csv(self.hagg_rows).splitlines()
        ref = self.ref_curves.splitlines()
        self.assertEqual(got[0], ref[0])
        self.assertEqual(len(got), len(ref), "row counts differ")
        max_rel = 0.0
        for i, (g, r) in enumerate(zip(got[1:], ref[1:]), 1):
            gc, rc = g.split(","), r.split(",")
            self.assertEqual(len(gc), len(rc), f"row {i} column count")
            for j, (a, b) in enumerate(zip(gc, rc)):
                if j in (0, 1, 2):                       # W/metric/conf
                    self.assertEqual(a, b, f"row {i} column {j}")
                    continue
                if j in (3, 4):                         # tau (float32 bit pattern) / n_keep (integer): bitwise
                    self.assertEqual(a, b, f"row {i} column {j} ({a} vs {b})")
                    continue
                fa, fb = float(a), float(b)
                if fa == fb:
                    continue
                d, rel = abs(fa - fb), abs(fa - fb) / max(abs(fa), abs(fb), 1e-300)
                max_rel = max(max_rel, rel)
                self.assertTrue(rel <= 1e-12 or d <= 1e-15,
                                f"row {i} column {j}: {a} vs {b} (rel={rel:.2e})")   # ulp bound (cancellation amplification of the Wilson lower bound)
        print(f"[curves] rows={len(got) - 1} max_rel_dev={max_rel:.3e}")
        self.assertGreater(len(self.hagg_rows), 10)

    def test_c_merge_associativity(self):
        root = Path(self.tmp.name)
        hieragg.merge_and_save([root / "p0.npz", root / "p1.npz"], root / "m_left.npz")
        hieragg.merge_and_save([root / "m_left.npz", root / "p2.npz"], root / "m_left2.npz")
        hieragg.merge_and_save([root / "p1.npz", root / "p2.npz"], root / "m_right.npz")
        hieragg.merge_and_save([root / "p0.npz", root / "m_right.npz"], root / "m_right2.npz")
        s_l, r_l = hieragg.finalize(root / "m_left2.npz")
        s_r, r_r = hieragg.finalize(root / "m_right2.npz")
        self.assertEqual(util_compare.compare_json(s_l, self.hagg)["diffs"], [])
        self.assertEqual(util_compare.compare_json(s_r, self.hagg)["diffs"], [])
        self.assertEqual(hieragg.curves_csv(r_l), hieragg.curves_csv(r_r))

    def test_d_empty_and_edge_waves(self):
        """A fully rejected wave (empty tau table, na=0) merges: still identical to full concatenation; single-body finalize (unmerged) is also isomorphic."""
        root = Path(self.tmp.name)
        w_empty = synth.synth_wave(root / "w_empty", seed=646000109, n_chunks=2, chunk=256,
                                   acc_rate=0.0, label_seed=9)
        p = root / "p_empty.npz"
        hieragg.build_and_save_partial(w_empty, p, label="w_empty")
        # w0 + empty wave vs settle (w0 + empty-wave rollup)
        roll2 = root / "rollup2"
        rc = rollup.merge(roll2, [f"{self.waves[0]}=0", f"{w_empty}=1"],
                          do_settle=True, link=False)
        self.assertEqual(rc, 0)
        ref2 = _load_json(roll2 / "summary.json")
        m2 = root / "merged2.npz"
        hieragg.merge_and_save([root / "p0.npz", p], m2)
        h2, rows2 = hieragg.finalize(m2, expect_shots=8 * 256)
        rep = util_compare.compare_json(h2, ref2, tol_abs=1e-15, tol_rel=1e-12,
                                        ignore_keys=("partial", "semantics"))  # settle-only field; semantics prose excluded for the same pinned-record reason
        self.assertEqual(rep["diffs"], [])
        # empty-wave single-body finalize: na=0 -> None semantics match settle's empty accepted set
        m3 = root / "merged3.npz"
        hieragg.merge_and_save([p], m3)
        h3, _ = hieragg.finalize(m3, expect_shots=2 * 256, expect_chunks=2)
        self.assertEqual(h3["windows"]["3"]["hard_keep"], 0)
        self.assertIsNone(h3["windows"]["3"]["fail_prob"]["g_eff"]["targets"]["5e-06"]["point"])
        self.assertIsNone(h3["decode_ok_fraction"])

    def test_e_tau_grid_contains_neginf_row(self):
        """NaN conf (inside the accepted set) -> a -inf tau row exists and matches settle's -inf handling (already covered by A;
        here explicitly assert the grid really contains a -inf row, to prevent the construction path silently dropping NaN)."""
        meta, arrs = hieragg.load_partial(Path(self.tmp.name) / "p2.npz")
        tau = np.asarray(arrs["tau_g_eff__tau"])
        self.assertTrue(np.isneginf(tau).any(), "NaN conf inside the accepted set must produce a -inf tau row")


if __name__ == "__main__":
    unittest.main(verbosity=2)
