# -*- coding: utf-8 -*-
"""Two-layer identity tests (campaign/identity.py): the A layer comes from the package and config,
unaffected by env; the B layer is record-only; the rollup / hieragg merge gates compare only the A layer. Pure CPU."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

from route2production_gpu.campaign import common, hieragg, identity as I, rollup
from route2production_gpu.campaign.tests import synth
from route2production_gpu.config import campaign as CC

CFG = {"seed_base": 646000000, "shots_per_chunk": 16384, "chunks_per_wave": 250}


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*a, **kw)
    return rc, buf.getvalue()


class TestPackageSha(unittest.TestCase):
    def test_tree_sha_rules(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            for rel in ("a.py", "k/x.cu", "k/y.h", "s.sh", "docs" "/d.py", "tests/t.py",
                        "campaign/tests/u.py", "gates/_src_unported/g.py", "notes.md"):
                (r / rel).parent.mkdir(parents=True, exist_ok=True)
                (r / rel).write_text(rel, encoding="utf-8")
            s0, files = I.package_code_scan(r)
            self.assertEqual(sorted(files), ["a.py", "k/x.cu", "k/y.h", "s.sh"])
            for rel in ("docs" "/d.py", "tests/t.py", "campaign/tests/u.py", "gates/_src_unported/g.py",
                        "notes.md"):
                (r / rel).write_text("changed", encoding="utf-8")
            self.assertEqual(I.package_code_sha(r), s0)          # excluded-path changes have no effect
            (r / "k/x.cu").write_text("changed", encoding="utf-8")
            self.assertNotEqual(I.package_code_sha(r), s0)
            (r / "k/x.cu").write_text("k/x.cu", encoding="utf-8")
            (r / "k/x.cu").rename(r / "k/z.cu")                    # paths enter the digest: a rename changes it
            self.assertNotEqual(I.package_code_sha(r), s0)


class TestAlgoIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = I.algo_identity(CFG)

    def test_components_and_sha(self):
        a = self.a
        for k in ("package_code_sha", "defaults", "deps_code", "assets", "counting", "shots_per_chunk",
                  "seed_domain", "core_sha", "algo_sha"):
            self.assertIn(k, a)
        self.assertEqual(a["seed_domain"]["seed_base"], 646000000)
        self.assertEqual(a["shots_per_chunk"], 16384)
        self.assertEqual(a["package_code_sha"], I.package_code_sha())
        self.assertIn("HIST_STEP", a["defaults"])                 # storage rules: HIST_* enters the A layer via defaults
        self.assertNotIn("store", json.dumps(a["seed_domain"]))    # store does not enter the A layer
        self.assertEqual(I.algo_identity(CFG)["algo_sha"], a["algo_sha"])   # determinism

    def test_env_does_not_change_identity(self):
        keys = ("RELAY_ITER_CAP", "RELAY_MSG_INT8", "BP_MSG_ENC", "R2P_LOG_LEVEL", "CUDA_VISIBLE_DEVICES",
                "R2P_LOW_VRAM", "R2P_NO_CUDA_GRAPHS")
        old = {k: os.environ.get(k) for k in keys}
        try:
            os.environ.update({"RELAY_ITER_CAP": "full", "RELAY_MSG_INT8": "1", "BP_MSG_ENC": "int8",
                               "R2P_LOG_LEVEL": "DEBUG", "CUDA_VISIBLE_DEVICES": "3",
                               "R2P_LOW_VRAM": "1", "R2P_NO_CUDA_GRAPHS": "1"})
            self.assertEqual(I.algo_identity(CFG)["algo_sha"], self.a["algo_sha"])
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_seed_domain_and_spc_change_a(self):
        b = I.algo_identity({**CFG, "seed_base": 647000000})
        self.assertNotEqual(b["algo_sha"], self.a["algo_sha"])
        self.assertEqual(b["core_sha"], self.a["core_sha"])       # the seed domain does not enter core
        c = I.algo_identity({**CFG, "shots_per_chunk": 8192})
        self.assertNotEqual(c["core_sha"], self.a["core_sha"])    # spc enters the A layer
        d = I.algo_diffs(self.a, b)
        self.assertTrue(any("seed_domain" in x for x in d), d)

    def test_missing_seed_base_raises(self):
        with self.assertRaises(ValueError) as cm:
            I.algo_identity({"shots_per_chunk": 16384, "chunks_per_wave": 250})
        self.assertIn("seed_base", str(cm.exception))
        with self.assertRaises(ValueError):
            I.algo_identity({**CFG, "seed_base": "646000000"})   # must be an integer

    def test_build_fingerprint_lazy(self):
        had_torch = "torch" in sys.modules
        b = I.build_fingerprint()
        if not had_torch:
            self.assertNotIn("torch", sys.modules)                # lazy loading: torch is not imported for fingerprints
        self.assertEqual(b["schema"], CC.BUILD_SCHEMA)
        self.assertNotIn("ts", b)                                 # no timestamp -> same machine+build = same sha
        self.assertEqual(I.build_sha(b), I.build_sha(I.build_fingerprint()))


class TestMergeGates(unittest.TestCase):
    """rollup (wave-file form / chunk form) and hieragg: differing A layer refused; B-layer-only differences pass and enter the report."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ident_gate_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _reduced(self, name, seed, *, algo=None, build=None):
        d = synth.synth_reduced_wave(self.root / name, seed, 3, 64, algo=algo or synth.synth_algo(shots_per_chunk=64),
                                     build=build)
        info, _ = common.check_wave_reduced(common.locate_in_run(d, CC.WAVE_REDUCED_NAME),
                                            shots=192, chunk=64, min_layer=3)
        common.atomic_write_json(d / CC.WAVE_COMPLETE_MARKER, {"wave_id": seed - 646000000, "seed": seed,
                                                               "chunk_digest_sha": info["chunk_digest_sha"]})
        return d

    def test_reduced_rollup_b_only_allowed(self):
        w0 = self._reduced("w0", 646000000, build=synth.synth_build("hostA", "2.5.1"))
        w1 = self._reduced("w1", 646000001, build=synth.synth_build("hostB", "2.6.0"))
        rc, out = quiet(rollup.merge, self.root / "R", [(str(w0), None), (str(w1), None)], do_settle=False)
        self.assertEqual(rc, 0, out)
        reg = json.loads((self.root / "R" / "rollup.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["mode"], "reduced")
        self.assertEqual(len(reg["builds"]), 2)
        self.assertTrue(reg["build_diffs"])
        man = json.loads((self.root / "R" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(man["identity"]["algo"]["algo_sha"], synth.synth_algo(shots_per_chunk=64)["algo_sha"])
        self.assertEqual(len(man["campaign"]["waves"]), 2)
        self.assertEqual(man["campaign"]["chunk_digest_sha_total"],
                         common.chunk_digest_list_sha([e["chunk_digest_sha"] for e in man["campaign"]["waves"]]))
        self.assertIn("B layer", out)

    def test_reduced_rollup_a_differs_refused(self):
        w0 = self._reduced("w0", 646000000)
        w1 = self._reduced("w1", 646000001, algo=synth.synth_algo(shots_per_chunk=64,
                                                                   package_code_sha="1" * 64))
        rc, out = quiet(rollup.merge, self.root / "R", [(str(w0), None), (str(w1), None)], do_settle=False)
        self.assertEqual(rc, 2)
        self.assertIn("package_code_sha", out)
        self.assertFalse((self.root / "R").exists())              # pre-checks/identity failed: no files written

    def test_reduced_rollup_requires_complete_marker(self):
        w0 = self._reduced("w0", 646000000)
        (w0 / CC.WAVE_COMPLETE_MARKER).unlink()
        rc, out = quiet(rollup.merge, self.root / "R", [(str(w0), None)], do_settle=False)
        self.assertEqual(rc, 2)
        self.assertIn("_COMPLETE", out)

    def test_chunk_rollup_and_hieragg_gates(self):
        a0 = synth.synth_algo()
        w0 = synth.synth_wave(self.root / "c0", 646000000, n_chunks=2, chunk=256, settle=False,
                              build=synth.synth_build("hostA"))
        w1 = synth.synth_wave(self.root / "c1", 646000001, n_chunks=2, chunk=256, settle=False,
                              build=synth.synth_build("hostB"))
        w2 = synth.synth_wave(self.root / "c2", 646000002, n_chunks=2, chunk=256, settle=False,
                              algo=synth.synth_algo(defaults={"SYNTH": 2}))
        rc, out = quiet(rollup.merge, self.root / "RB", [(f"{w0}=0", None), (f"{w1}=1", None)],
                        do_settle=False, mode="chunks")
        self.assertEqual(rc, 0, out)
        rc, out = quiet(rollup.merge, self.root / "RA", [(f"{w0}=0", None), (f"{w2}=2", None)],
                        do_settle=False, mode="chunks")
        self.assertEqual(rc, 2)
        self.assertIn("algo.defaults", out)
        p0, p1, p2 = (self.root / f"p{i}.npz" for i in range(3))
        for w, p in ((w0, p0), (w1, p1), (w2, p2)):
            hieragg.build_and_save_partial(w, p)
        m = hieragg.merge_partials([p0, p1])                       # B-layer-only difference: allowed
        meta = json.loads(str(m["meta"]))
        self.assertEqual(len(meta["builds"]), 2)
        self.assertEqual(meta["identity"]["algo"]["algo_sha"], a0["algo_sha"])
        with self.assertRaises(common.ChunkError) as cm:
            hieragg.merge_partials([p0, p2])
        self.assertIn("A-layer", str(cm.exception))

    def test_bench_core_readback_mismatch(self):
        w0 = self._reduced("w0", 646000000)
        mp = common.locate_in_run(w0, "manifest.json")
        man = json.loads(mp.read_text(encoding="utf-8"))
        man["identity"] = {"algo_core": {"core_sha": "f" * 64}}
        mp.write_text(json.dumps(man), encoding="utf-8")
        with self.assertRaises(common.ChunkError) as cm:
            common.read_identity(man, w0)
        self.assertIn("core_sha", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_package_code_sha_ignores_build_dirs_and_symlinks(tmp_path):
    """Build artifacts (_build/ at any level) and symlinks stay out of package_code_sha."""
    from route2production_gpu.campaign import identity
    root = tmp_path / "pkg"
    (root / "sampler").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n")
    base, _ = identity.package_code_scan(root)
    (root / "sampler" / "_build" / "core" / "magna").mkdir(parents=True)
    (root / "sampler" / "_build" / "core" / "magna" / "m.py").write_text("y = 2\n")
    (root / "_build" / "kernels").mkdir(parents=True)
    (root / "_build" / "kernels" / "k.cu").write_text("//\n")
    try:
        (root / "link.py").symlink_to(root / "a.py")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is not available on this platform: {exc}")
    assert identity.package_code_scan(root)[0] == base
    (root / "b.py").write_text("z = 3\n")
    assert identity.package_code_scan(root)[0] != base
