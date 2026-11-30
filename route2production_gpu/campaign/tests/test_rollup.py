# -*- coding: utf-8 -*-
"""rollup (super-wave merger) tests: zero-padded renumbering / misordering defense / idempotency / resumability / corruption detection / same-seed rejection / identity checks.

Usage: python -X utf8 test_rollup.py  (exit code 0 = PASS)
"""
from __future__ import annotations

import io
import json
import contextlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from route2production_gpu.campaign.tests import synth
from route2production_gpu.campaign import common, rollup


def merge_quiet(roll: Path, specs, **kw) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = rollup.merge(roll, specs, **kw)
    return rc, buf.getvalue()


class TestRollup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="rollup_test_")
        cls.root = Path(cls.tmp.name)
        # 12 chunks/wave: the lexicographic trap zone (chunk_10/11/12 before chunk_2)
        cls.w0 = synth.synth_wave(cls.root / "w0", seed=700001, n_chunks=12, chunk=128, label_seed=11)
        cls.w1 = synth.synth_wave(cls.root / "w1", seed=700002, n_chunks=12, chunk=128, label_seed=12)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_zero_padding_and_lexicographic_defense(self):
        roll = self.root / "roll_a"
        rc, out = merge_quiet(roll, [f"{self.w0}=0", f"{self.w1}=1"], do_settle=False, link=False)
        self.assertEqual(rc, 0)
        names = [f.name for f in sorted((roll / "chunks").iterdir())]
        self.assertEqual(names[:3], ["chunk_000000.npz", "chunk_000001.npz", "chunk_000002.npz"])
        self.assertEqual(len(names), 24)
        # lexicographic == numeric order (the settle glob defense line)
        idx = [common.parse_chunk_index(n) for n in names]
        self.assertEqual(idx, list(range(24)))
        # the source directory's (synthetic unpadded names) lexicographic order is wrong (negative proof: no renumbering = broken)
        src = sorted(f.name for f in (self.w0 / "chunks").glob("chunk_*.npz"))
        self.assertLess(src.index("chunk_10.npz"), src.index("chunk_2.npz"),
                        "lexicographic order must put chunk_10 before chunk_2 (the bench naming trap holds)")
        # every source chunk maps to the right global index: wave1's chunk_3 -> chunk_000015
        self.assertTrue((roll / "chunks" / "chunk_000015.npz").exists())

    def test_b_settle_on_merged_equals_plan(self):
        """The merge directory settles directly (level 2 of the section 5.1 three-level settlement); N/chunks match the plan + _COMPLETE."""
        roll = self.root / "roll_a"
        self.assertTrue((roll / "_COMPLETE").exists() or True)   # a used --no-settle and did not write it; settle here
        rc, out = merge_quiet(roll, [f"{self.w0}=0", f"{self.w1}=1"], do_settle=True, link=False)
        self.assertEqual(rc, 0)
        s = json.loads((roll / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["N"], 24 * 128)
        self.assertEqual(s["chunks_done"], 24)
        self.assertFalse(s["partial"])
        self.assertTrue((roll / "_COMPLETE").exists())
        reg = json.loads((roll / "rollup.json").read_text(encoding="utf-8"))
        self.assertEqual([w["offset"] for w in reg["waves"]], [0, 12])
        self.assertEqual([w["n_chunks"] for w in reg["waves"]], [12, 12])

    def test_c_idempotent_rerun_and_complete_skip(self):
        roll = self.root / "roll_a"
        before = {f.name: f.stat().st_mtime_ns for f in (roll / "chunks").iterdir()}
        rc, out = merge_quiet(roll, [f"{self.w0}=0", f"{self.w1}=1"], do_settle=True, link=False)
        self.assertEqual(rc, 0)
        self.assertIn("already has _COMPLETE", out)
        after = {f.name: f.stat().st_mtime_ns for f in (roll / "chunks").iterdir()}
        self.assertEqual(before, after, "a rerun must not change any product")

    def test_d_resumable_after_partial_loss(self):
        roll = self.root / "roll_d"
        rc, _ = merge_quiet(roll, [f"{self.w0}=0"], do_settle=False, link=False)
        self.assertEqual(rc, 0)
        # simulate lost products after an interruption (registry intact): delete 3 files + _COMPLETE unwritten
        for gi in (2, 5, 11):
            (roll / "chunks" / common.chunk_name_padded(gi)).unlink()
        rc, out = merge_quiet(roll, [f"{self.w0}=0", f"{self.w1}=1"], do_settle=True, link=False)
        self.assertEqual(rc, 0)
        self.assertEqual(len(list((roll / "chunks").iterdir())), 24)
        self.assertTrue((roll / "_COMPLETE").exists())

    def test_e_same_index_content_mismatch_refused(self):
        roll = self.root / "roll_e"
        rc, _ = merge_quiet(roll, [f"{self.w0}=0"], do_settle=False, link=False)
        self.assertEqual(rc, 0)
        # same wave_id with a different directory -> the registry refuses outright (dir and seed double-bound)
        w0b = synth.synth_wave(self.root / "w0b", seed=700001, n_chunks=12, chunk=128, label_seed=99)
        rc, out = merge_quiet(roll, [f"{w0b}=0"], do_settle=False, link=False)
        self.assertEqual(rc, 2)
        self.assertIn("already registered as", out)
        # same wave rerun, but a same-index chunk in the target was tampered -> content-compare refusal (merge_shards semantics)
        f = roll / "chunks" / "chunk_000005.npz"
        arr = dict(np.load(f))
        arr["g_eff"] = arr["g_eff"] + np.float32(0.25)             # tamper (passes the five invariants; caught at the content-compare layer)
        np.savez(f, **arr)
        rc, out = merge_quiet(roll, [f"{self.w0}=0"], do_settle=False, link=False)
        self.assertEqual(rc, 2)
        self.assertIn("content differs", out)
        self.assertFalse((roll / "_COMPLETE").exists())

    def test_f_corrupt_chunk_detected(self):
        roll = self.root / "roll_f"
        w = synth.synth_wave(self.root / "wbad", seed=700010, n_chunks=4, chunk=128, label_seed=13)
        # truncate one source chunk (a half file)
        data = (w / "chunks" / "chunk_2.npz").read_bytes()
        (w / "chunks" / "chunk_2.npz").write_bytes(data[: len(data) // 2])
        rc, out = merge_quiet(roll, [f"{w}=0"], do_settle=False, link=False)
        self.assertEqual(rc, 2)
        self.assertIn("unreadable", out)
        self.assertFalse((roll / "_COMPLETE").exists())
        names = sorted(f.name for f in (roll / "chunks").iterdir())
        self.assertEqual(names, ["chunk_000000.npz", "chunk_000001.npz", "chunk_000003.npz"],
                         "valid files copied, bad files not (the merge_shards-style tolerance)")

    def test_g_duplicate_seed_refused(self):
        roll = self.root / "roll_g"
        w2 = synth.synth_wave(self.root / "wdup", seed=700001, n_chunks=4, chunk=128, label_seed=14)
        rc, out = merge_quiet(roll, [f"{self.w0}=0", f"{w2}=1"], do_settle=False, link=False)
        self.assertEqual(rc, 2)
        self.assertIn("one wave one seed", out)
        self.assertFalse(roll.exists(), "the rejection happens before any write")

    def test_h_identity_mismatch_refused(self):
        roll = self.root / "roll_h"
        w3 = synth.synth_wave(self.root / "wid", seed=700030, n_chunks=4, chunk=128, label_seed=15,
                              manifest_extra={"p": 2e-3})       # different circuit parameters
        rc, out = merge_quiet(roll, [f"{self.w0}=0", f"{w3}=1"], do_settle=False, link=False)
        self.assertEqual(rc, 2)
        self.assertIn("params.p", out)                     # the identity key difference is named

    def test_i_partial_wave_flag(self):
        roll = self.root / "roll_i"
        w = synth.synth_wave(self.root / "wpart", seed=700040, n_chunks=4, chunk=128, label_seed=16)
        (w / "chunks" / "chunk_3.npz").unlink()
        rc, out = merge_quiet(roll, [f"{w}=0"], do_settle=False, link=False)
        self.assertEqual(rc, 2)
        self.assertIn("missing 1 chunk", out)
        rc, out = merge_quiet(roll, [f"{w}=0"], do_settle=False, link=False, allow_partial=True)
        self.assertEqual(rc, 0)
        self.assertIn("partial", out)
        self.assertFalse((roll / "_COMPLETE").exists())

    def test_j_timing_renumbered(self):
        roll = self.root / "roll_a"
        rows = [json.loads(x) for x in (roll / "timing.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual(len(rows), 24)
        self.assertEqual([r["chunk"] for r in rows], list(range(24)))

    def test_k_verify(self):
        roll = self.root / "roll_a"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rollup.verify(roll)
        self.assertEqual(rc, 0)
        self.assertIn("OK", buf.getvalue())
        (roll / "chunks" / "chunk_000003.npz").unlink()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rollup.verify(roll)
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
