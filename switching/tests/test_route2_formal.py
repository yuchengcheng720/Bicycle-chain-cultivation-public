# -*- coding: utf-8 -*-
"""Entry-point gate for run_formal --route 2 (magna true T + external controller, run/route2_magna.py).

Small case: l=2 single (pipe, absolute frame) rounds13=2, p=1e-3, a few hundred shots (test-sized; formal
batches are l=5 catm3z).
1. there is no --confirm-untuned-relay flag (passing it is an argparse error), and batches can be created with
   no flag; rejections (--baseline, --min-layer != 3, route 1 with --check)
   still exit 2 and create no directory;
2. end to end: the same seed twice is bit-identical (except timing fields); workers 1 and 2 identical; summary /
   curves / _COMPLETE all present; the final seven parameters enter manifest params.relay_kwargs and relay_kwargs,
   relay_params_status starts with final, no WARNING;
3. resume: after deleting one chunk --resume refills only that chunk, bit-identical to the original value; parameter
   mismatch / code sha256 mismatch / different relay_params_status without params.relay_kwargs -> rejected
   (exit 2);
4. alignment assertion: after tampering the detector <-> record mapping run_chunk raises Route2AlignmentError;
5. the final parameters = initial_relay_kwargs(2) with only three changes (interval upper bound 0.54 -> 0.48,
   pre_iter 80 -> 60, num_sets 400 -> 500); ROUTE_FILES[2] files all present.
Cases needing magna use importorskip("magna"); tests write only tmp_path and never touch results/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from run import run_formal as rf
from run import route2_magna as r2

BASE = ["--route", "2", "--check", "single", "--l", "2", "--rounds", "2", "--shots", "400", "--chunk", "100",
        "--seed", "7", "--allow-seed-overlap"]          # same-seed rerun reconciliation (seed-interval checks live
                                                        # in test_seed_overlap.py)


def _run(tmp_path, *extra, run_id="r", workers="1"):
    return rf.main(BASE + ["--out-root", str(tmp_path), "--run-id", run_id, "--workers", workers, *extra])


def _chunks(run_dir: Path) -> dict:
    return {f.name: dict(np.load(f)) for f in sorted((run_dir / "chunks").glob("chunk_*.npz"))}


def _same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for name in a:
        assert set(a[name]) == set(r2.CHUNK_FIELDS)
        for k in r2.CHUNK_FIELDS:
            if k in r2.NONDETERMINISTIC_FIELDS:
                continue
            assert a[name][k].dtype == b[name][k].dtype and a[name][k].tobytes() == b[name][k].tobytes(), (name, k)


#: final seven Relay-BP parameters for route 2 (shared by T/Y; the interval is a list after a JSON round-trip)
FINAL = {"alpha": 0.85, "gamma0": 0.2, "gamma_dist_interval": [-0.24, 0.48], "num_sets": 500,
         "pre_iter": 60, "set_max_iter": 60, "stop_nconv": 5}


# ---------------------------------------------------------------------------------------------
# 1. entry gate (magna not needed: rejections happen before the magna check)
# ---------------------------------------------------------------------------------------------
def test_no_confirm_untuned_flag(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        rf.main(BASE + ["--out-root", str(out), "--confirm-untuned-relay"])
    assert e.value.code == 2 and not out.exists()
    assert not hasattr(rf.build_arg_parser().parse_args([]), "confirm_untuned_relay")


@pytest.mark.parametrize("extra", [["--baseline"], ["--min-layer", "2"]])
def test_route2_rejects_exit2_no_dir(tmp_path, extra):
    out = tmp_path / "out"
    assert rf.main(BASE + ["--out-root", str(out), *extra]) == 2
    assert not out.exists()


def test_route1_rejects_route2_flags(tmp_path):
    out = tmp_path / "out"
    assert rf.main(["--route", "1", "--shots", "10", "--seed", "1", "--out-root", str(out), "--check", "single"]) == 2
    assert not out.exists()


def test_final_params_and_files():
    from _vendor.relay_core import production_relay_kwargs
    final = {**FINAL, "gamma_dist_interval": (-0.24, 0.48)}
    assert dict(r2.RELAY_KWARGS_ROUTE2) == final
    assert r2.RELAY_PARAMS_STATUS.startswith("final") and r2.AUG_C_STATUS == "c = 2.4 (same value as route 1)"
    assert not hasattr(r2, "UNTUNED_RELAY_KWARGS_ROUTE2") and not hasattr(r2, "UNTUNED_WARNING")
    # relative to the tuning start initial_relay_kwargs(2) = production_relay_kwargs("BC(3,7)") with alpha 0.85,
    # only three entries change
    start = {**production_relay_kwargs("BC(3,7)"), "alpha": 0.85}
    assert {k for k in final if final[k] != start[k]} == {"gamma_dist_interval", "pre_iter", "num_sets"}
    assert (start["gamma_dist_interval"], start["pre_iter"], start["num_sets"]) == ((-0.24, 0.54), 80, 400)
    alpha, kw, status = rf.resolve_relay_params("", None, route=2)
    assert (alpha, kw, status) == (0.85, final, r2.RELAY_PARAMS_STATUS)
    alpha, kw, status = rf.resolve_relay_params("", 0.9, route=2)
    assert alpha == 0.9 and kw == {**final, "alpha": 0.9} and status.startswith(r2.RELAY_PARAMS_STATUS)
    # workers take the seven parameters only from params: a missing relay_kwargs key is a KeyError (no fallback to
    # constants)
    assert r2.relay_kwargs({"relay_kwargs": FINAL}) == final
    with pytest.raises(KeyError):
        r2.relay_kwargs({"relay_alpha": 0.85})
    for f in rf.code_files(2):
        assert (rf.CODE_ROOT / f).is_file(), f


# ---------------------------------------------------------------------------------------------
# 2-4. magna required
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def magna_ok():
    pytest.importorskip("magna")
    ver, sha, err = r2.magna_installed()
    if err is not None or ver != r2.EXPECTED_MAGNA_VERSION:
        pytest.skip(f"magna patched build not in place: {ver} {err}")
    return ver


@pytest.fixture(scope="module")
def ref_run(tmp_path_factory, magna_ok):
    root = tmp_path_factory.mktemp("r2ref")
    assert _run(root, run_id="ref") == 0
    return root / "ref"


def test_end_to_end_outputs(ref_run):
    for f in ("manifest.json", "summary.json", "curves.csv", "timing.jsonl", "run.log", "_COMPLETE"):
        assert (ref_run / f).exists(), f
    man = json.loads((ref_run / "manifest.json").read_text(encoding="utf-8"))
    assert man["relay_params_status"] == r2.RELAY_PARAMS_STATUS and "WARNING" not in man
    assert man["params"]["relay_params_status"] == r2.RELAY_PARAMS_STATUS and r2.RELAY_PARAMS_STATUS.startswith("final")
    assert man["relay_kwargs"] == FINAL and man["params"]["relay_kwargs"] == FINAL
    assert man["params"]["aug_c_status"] == r2.AUG_C_STATUS and man["params"]["aug_iter_penalty_c"] == 2.4
    assert man["env"]["magna_quantum"] == r2.EXPECTED_MAGNA_VERSION and man["env"]["magna_so_sha256"]
    assert man["circuit"]["twin_gate"]["groups_lprime"] <= man["circuit"]["twin_gate"]["groups_abs"]
    s = json.loads((ref_run / "summary.json").read_text(encoding="utf-8"))
    assert not s.get("WARNING") and s["relay_params_status"] == r2.RELAY_PARAMS_STATUS
    assert s["N"] == 400 and not s["partial"] and s["weights_all_one"]
    row = s["windows"]["3"]
    data = {k: np.concatenate([c[k] for c in _chunks(ref_run).values()]) for k in r2.CHUNK_FIELDS}
    acc = data["accepted"]
    assert row["hard_keep"] == int(acc.sum()) > 0
    assert np.array_equal(acc, data["first_layer"] > 3) and np.array_equal(acc, data["decoded"])
    assert np.all(data["fail_prob"][~acc] == 0) and np.all((0 <= data["fail_prob"]) & (data["fail_prob"] <= 1))
    assert np.isnan(data["g_eff_aug"][~acc]).all() and not np.isnan(data["g_eff_aug"][acc]).any()
    assert np.isclose(row["fail_prob"]["no_gap_filter"]["err"], float(data["fail_prob"][acc].mean()))
    assert np.all(data["frame"][~acc] == 0) and data["frame"].dtype == np.uint64
    assert data["acc_dets_packed"].shape[0] == int(acc.sum())
    log = (ref_run / "run.log").read_text(encoding="utf-8")
    assert "UNTUNED" not in log and "untuned" not in log
    head = (ref_run / "curves.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head.endswith(",err_se") and head.startswith("W,metric,confidence,tau")


def test_same_seed_bitwise_and_workers(tmp_path, ref_run):
    assert _run(tmp_path, run_id="again") == 0
    _same(_chunks(ref_run), _chunks(tmp_path / "again"))
    assert _run(tmp_path, run_id="w2", workers="2") == 0
    _same(_chunks(ref_run), _chunks(tmp_path / "w2"))


def test_resume_and_rejections(tmp_path, ref_run, capsys):
    import shutil
    rd = tmp_path / "res"
    shutil.copytree(ref_run, rd)
    (rd / "_COMPLETE").unlink()
    (rd / "chunks" / "chunk_000002.npz").unlink()
    m = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    m["params"]["run_dir"] = str(rd)
    (rd / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    # parameter mismatch: rejected
    assert rf.main(["--resume", str(rd), "--seed", "8"]) == 2
    assert rf.main(["--resume", str(rd), "--check", "catm3z"]) == 2
    # code sha256 mismatch: rejected
    bad = json.loads(json.dumps(m))
    bad["code_sha256"]["switching/run/route2_magna.py"] = "0" * 64
    (rd / "manifest.json").write_text(json.dumps(bad, ensure_ascii=False, indent=1), encoding="utf-8")
    assert rf.main(["--resume", str(rd)]) == 2
    # a manifest with a different relay_params_status and no params.relay_kwargs: rejected, never resumed with
    # the current parameters
    old = json.loads(json.dumps(m))
    old["params"]["relay_params_status"] = "untuned-placeholder: initial_relay_kwargs(2), alpha 0.85"
    del old["params"]["relay_kwargs"]
    (rd / "manifest.json").write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    capsys.readouterr()
    assert rf.main(["--resume", str(rd)]) == 2
    out = capsys.readouterr().out
    assert "relay_params_status" in out and "relay_kwargs" in out
    (rd / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    assert not (rd / "chunks" / "chunk_000002.npz").exists()
    # normal resume: refills only chunk 2, bit-identical to the original value
    before = {f.name: f.stat().st_mtime_ns for f in (rd / "chunks").glob("*.npz")}
    assert rf.main(["--resume", str(rd)]) == 0
    after = {f.name: f.stat().st_mtime_ns for f in (rd / "chunks").glob("*.npz")}
    assert set(after) - set(before) == {"chunk_000002.npz"} and all(after[k] == before[k] for k in before)
    _same(_chunks(ref_run), _chunks(rd))
    assert (rd / "_COMPLETE").exists()
    assert rf.main(["--resume", str(rd)]) == 0          # already complete: nothing to do


def test_alignment_assert(magna_ok):
    from routes.route1 import P_INIT_STEANE_CULTIVATION
    P = dict(p=1e-3, p_init=P_INIT_STEANE_CULTIVATION, l=2, rounds=2, check="single", min_layer=3, seed=3,
             relay_seed=3, relay_alpha=0.85, relay_kwargs=dict(r2.RELAY_KWARGS_ROUTE2), aug_iter_penalty_c=2.4,
             row_cache_size=1000)
    w = r2.Route2Worker(P)
    arr, info = w.run_chunk(0, 50)                    # normal: all per-shot checks pass
    assert info["n"] == 50 and arr["accepted"].sum() == info["accepted"]
    # tampered callback log (recorded detector bit 0 flipped): detectors / acceptance bits recomputed from the magna
    # records no longer match the log
    class _FlipList(list):
        def append(self, x):
            x = x.copy()
            x[0] ^= 1
            super().append(x)

    class _FlipState(r2._State):
        def reset(self):
            super().reset()
            self.dets = _FlipList()

    w.st = _FlipState()
    with pytest.raises(r2.Route2AlignmentError):
        w.run_chunk(1, 20)
