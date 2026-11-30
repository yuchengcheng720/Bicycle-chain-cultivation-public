# -*- coding: utf-8 -*-
"""run/run_formal.py and run/settle.py: route 1 small-sample smoke test with resume validation, wide-mask settlement,
fast-backend defaults and manifest, and the fast-backend end-to-end determinism gate (worker count / chunk
assignment / cache capacity).

Tests write only tmp_path and never touch results/.
"""
import json

import numpy as np
import pytest

from run import run_formal as rf
from run import settle as st

SEED = 20261018


def _new_run(tmp_path, *extra):
    argv = ["--route", "1", "--shots", "400", "--chunk", "200", "--workers", "1", "--seed", str(SEED),
            "--out-root", str(tmp_path), "--run-id", "smoke", *extra]
    return rf.main(argv), tmp_path / "smoke"


def test_route1_smoke_resume_and_guards(tmp_path, capsys):
    rc, run_dir = _new_run(tmp_path)
    assert rc == 0 and (run_dir / "_COMPLETE").exists()
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    P, C = man["params"], man["circuit"]
    assert {"route", "l", "rounds", "p", "p_init", "min_layer", "shots", "chunk", "seed", "relay_alpha",
            "relay_code", "aug_iter_penalty_c"} <= set(P)
    assert (P["route"], P["l"], P["rounds"], P["min_layer"], P["relay_code"], P["relay_alpha"]) == \
        (1, 3, 3, 1, "BC(3,7)", 1.15)
    assert P["p_init"] == 3.356e-7 and P["aug_iter_penalty_c"] == 2.4  # formal defaults (zflag + reshuffle batch)
    # final seven route 1 Relay-BP parameters (independent of the soft filter: c = 2.4 unchanged)
    final = {"alpha": 1.15, "gamma0": 0.2, "gamma_dist_interval": [-0.24, 0.54],
             "num_sets": 500, "pre_iter": 40, "set_max_iter": 80, "stop_nconv": 5}
    assert P["relay_kwargs"] == final and man["relay_kwargs"] == final
    assert P["relay_params_status"].startswith("final")
    assert rf.chunk_relay_kwargs(P) == {**final, "gamma_dist_interval": (-0.24, 0.54)}
    assert C["num_observables"] == 12 and C["ring_pairs"] == [[k, k + 6] for k in range(6)]
    assert len(C["ring_labels"]) == 6 and C["num_detectors"] > 0 and len(C["sha256"]) == 64
    for f in ("switching/routes/route1.py", "switching/core/timeline.py", "switching/core/boundaries.py",
              "decoder_soft_output_filter/soft_output_decoder.py", "decoder_soft_output_filter/_vendor/relay_core.py"):
        assert len(man["code_sha256"][f]) == 64
    assert {"python", "numpy", "stim", "ldpc", "relay_bp_bc", "relay_bp_bc_so_sha256", "system", "machine",
            "platform"} <= set(man["env"])
    assert P["relay_backend"] == "fast" and P["relay_seed"] == SEED and man["relay"]["backend"] == "fast"

    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert not s["partial"] and s["N"] == 400 and s["num_observables"] == 12
    for W, row in s["windows"].items():
        assert 0.0 <= row["hard_retention"] <= 1.0
        e = row["any"]["no_gap_filter"]["err"] if "no_gap_filter" in row["any"] else row["any"]["err"]
        assert 0.0 <= e <= 1.0
    assert set(s["windows"]) == {"1", "2", "3", "4"}
    assert s["windows"]["4"]["decoded_equals_raw"]
    assert s["timing"]["cpu_s_per_shot"] > 0
    assert {"row_hits", "row_misses", "sector_hits", "sector_misses", "row_hit_rate_unique"} <= set(s["timing"]["cache"])
    assert (run_dir / "curves.csv").exists()

    # completed run: --resume is a no-op (files untouched)
    before = {f.name: f.stat().st_mtime_ns for f in run_dir.iterdir()}
    assert rf.main(["--resume", str(run_dir), "--workers", "1"]) == 0
    assert {f.name: f.stat().st_mtime_ns for f in run_dir.iterdir()} == before

    # run_id collision rejected
    assert _new_run(tmp_path)[0] == 2

    # incomplete run + tampered code sha -> rejected; after restoring it, resume refills, and the refilled chunk is
    # byte-identical to the original
    last = run_dir / "chunks" / "chunk_000001.npz"
    orig = dict(np.load(last))
    last.unlink()
    (run_dir / "_COMPLETE").unlink()
    good = man["code_sha256"]["switching/routes/route1.py"]
    man["code_sha256"]["switching/routes/route1.py"] = "0" * 64
    (run_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    capsys.readouterr()
    assert rf.main(["--resume", str(run_dir), "--workers", "1"]) == 2
    assert "switching/routes/route1.py" in capsys.readouterr().out
    assert not last.exists() and not (run_dir / "_COMPLETE").exists()
    man["code_sha256"]["switching/routes/route1.py"] = good
    (run_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    # explicit CLI parameter disagreeing with the manifest -> rejected
    assert rf.main(["--resume", str(run_dir), "--workers", "1", "--seed", str(SEED + 1)]) == 2
    assert rf.main(["--resume", str(run_dir), "--workers", "1"]) == 0
    assert (run_dir / "_COMPLETE").exists()
    again = dict(np.load(last))
    assert set(again) == set(orig) and all(again[k].tobytes() == orig[k].tobytes() for k in orig)


def test_defaults_fast_chunk20000_and_manifest(tmp_path):
    """New-batch defaults: relay_backend=fast, chunk=20000; the manifest records backend / version / fingerprint /
    seed derivation / iteration semantics / cache capacity; resume rejects a manifest whose backend differs or lacks
    the backend key."""
    ap = rf.build_arg_parser()
    args = ap.parse_args(["--route", "1", "--shots", "1000000", "--seed", "7"])
    P = rf.make_params(args, tmp_path)
    assert (P["relay_backend"], P["chunk"], P["relay_seed"], P["row_cache_size"]) == ("fast", 20000, 7, 200_000)
    assert rf.default_run_id(P) == "route1_T_l3_p0.001_R3_N1000000_seed7"

    man = rf.new_manifest(args, tmp_path / "run")
    R = man["relay"]
    from _vendor.relay_fast import EXPECTED_VERSION
    assert R["backend"] == "fast" and R["version"] == EXPECTED_VERSION == man["env"]["relay_bp_bc"]
    assert R["so_sha256"] == man["env"]["relay_bp_bc_so_sha256"] and len(R["so_sha256"]) == 64
    assert len(R["wheel_sha256"]) == 64 and R["run_seed"] == 7 and R["row_cache_size"] == 200_000
    # the vendored wheel for this platform (Linux: the original manylinux build), and the installed extension module
    # is the copy inside it
    import platform
    if platform.system() == "Linux":
        assert R["wheel"] == "vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl"
    assert R["so_matches_vendored_wheel"] is True
    assert "seed_derivation" in R and "iterations_semantics" in R and "row_seed" in R
    assert len(man["code_sha256"]["decoder_soft_output_filter/_vendor/relay_fast.py"]) == 64
    assert {"relay_bp_bc", "relay_bp_bc_so_sha256"} <= set(rf.ENV_CHECK_KEYS)
    assert rf.resume_diffs(ap.parse_args([]), man) == []
    assert rf.resume_diffs(ap.parse_args(["--row-cache-size", "5"]), man) == []        # no output impact, may change
    man["env"]["relay_bp_bc_so_sha256"] = "0" * 64
    assert any("relay_bp_bc_so_sha256" in d for d in rf.resume_diffs(ap.parse_args([]), man))
    del man["params"]["relay_backend"]
    assert any("relay_backend" in d for d in rf.resume_diffs(ap.parse_args([]), man))


def _chunks_of(run_dir):
    return {f.name: dict(np.load(f)) for f in sorted((run_dir / "chunks").glob("chunk_*.npz"))}


def _assert_same_chunks(a, b, tag):
    assert set(a) == set(b), tag
    for name in a:
        assert set(a[name]) == set(b[name]), (tag, name)
        for k in a[name]:
            x, y = a[name][k], b[name][k]
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (tag, name, k)


def test_fast_end_to_end_determinism(tmp_path):
    """fast-backend end-to-end gate: 1 worker / 2 workers (fork pool) / different assignments and orders of chunks to
    decoders / full row cache large-small-zero -- chunk output npz identical bit for bit in all fields."""
    base = ["--route", "1", "--shots", "800", "--chunk", "200", "--seed", str(SEED), "--out-root", str(tmp_path),
            "--allow-seed-overlap"]                    # several runs at the same seed, reconciled bit for bit
    runs = {"w1": ["--workers", "1"], "w2": ["--workers", "2"], "c0": ["--workers", "1", "--row-cache-size", "0"],
            "c3": ["--workers", "1", "--row-cache-size", "3"]}
    for name, extra in runs.items():
        assert rf.main(base + ["--run-id", name] + extra) == 0
    ref = _chunks_of(tmp_path / "w1")
    assert len(ref) == 4 and any(c["decoded"].any() for c in ref.values())
    for name in ("w2", "c0", "c3"):
        _assert_same_chunks(ref, _chunks_of(tmp_path / name), name)
    tim = {n: json.loads((tmp_path / n / "summary.json").read_text(encoding="utf-8"))["timing"]["cache"] for n in runs}
    assert tim["w1"]["row_hits"] > 0 and tim["c0"]["row_hits"] == 0

    # different assignment: two decoders (each freshly built, caches not shared), chunks 3,1 to the first and 2,0 to
    # the second
    man = json.loads((tmp_path / "w1" / "manifest.json").read_text(encoding="utf-8"))
    d = tmp_path / "perm"
    (d / "chunks").mkdir(parents=True)
    params = {**man["params"], "run_dir": str(d)}
    for group in ((3, 1), (2, 0)):
        rf._worker_init(params)
        for i in group:
            rf.decode_chunk(i)
    _assert_same_chunks(ref, _chunks_of(d), "perm")


def test_fast_spawn_workers_match_serial(tmp_path):
    """Same-machine gate for the spawn pool: 2 workers with --start-method spawn match the 1-worker serial chunks bit
    for bit in all fields; --start-method does not enter params and is not compared on resume."""
    base = ["--route", "1", "--shots", "600", "--chunk", "200", "--seed", str(SEED), "--out-root", str(tmp_path),
            "--allow-seed-overlap"]                    # two runs at the same seed, reconciled bit for bit
    assert rf.main(base + ["--run-id", "w1", "--workers", "1"]) == 0
    assert rf.main(base + ["--run-id", "s2", "--workers", "2", "--start-method", "spawn"]) == 0
    ref = _chunks_of(tmp_path / "w1")
    assert len(ref) == 3 and any(c["decoded"].any() for c in ref.values())
    _assert_same_chunks(ref, _chunks_of(tmp_path / "s2"), "spawn")
    man = json.loads((tmp_path / "s2" / "manifest.json").read_text(encoding="utf-8"))
    assert "start_method" not in man["params"]
    assert rf.mp_start_method("spawn") == "spawn" and rf.mp_start_method(None) in ("fork", "spawn")
    with pytest.raises(ValueError):
        rf.mp_start_method("forkserver2")


def test_route2_baseline_rejected(tmp_path):
    """Route 2 does not support --baseline (exit 2, no directory created). Route 2 batches need no confirmation
    flag, see tests/test_route2_formal.py."""
    assert rf.main(["--route", "2", "--baseline", "--shots", "10", "--seed", "1", "--out-root", str(tmp_path)]) == 2
    assert not any(tmp_path.iterdir())


def test_wide_mask_k20_per_ring_counts():
    """k = 20 (route 2 l=5: 10 rings, layout (r, r+10)): bits 16..19 are not lost, per-ring X/Y/Z counts and every
    metric are correct."""
    k, nring = 20, 10
    pairs = [(r, r + nring) for r in range(nring)]
    rng = np.random.default_rng(3)
    n = 500
    bits = (rng.random((n, k)) < 0.05).astype(np.uint8)
    bits[0] = 0
    bits[0, 19] = 1                         # only ZbarZ_R flips (ring 9, class X) -- the bit a uint16 mask would lose
    bits[1] = 0
    bits[1, [9, 19]] = 1                    # both bits of ring 9 flip (class Y)
    mask = st.pack_mask(bits)
    assert mask.dtype == np.uint64 and np.array_equal(st.unpack_mask(mask, k), bits)
    assert int(mask[0]) == 1 << 19

    x, z = bits[:, :nring].astype(bool), bits[:, nring:].astype(bool)
    want = np.stack([(z & ~x).sum(0), (x & z).sum(0), (x & ~z).sum(0)])     # row order X, Y, Z
    fm = st.failure_metrics_wide(mask, k, pairs)
    assert np.array_equal(fm["any"], bits.any(1))
    assert np.allclose(fm["per_ring"], (x | z).sum(1) / nring)
    w = np.where(x & ~z, 1.0, np.where(z, 0.5, 0.0))
    assert np.allclose(fm["weighted"], 1 - np.prod(1 - w, axis=1))
    assert np.allclose(fm["per_ring_weighted"], w.sum(1) / nring)

    data = {"decoded": np.ones(n, bool), "resid": mask, "raw_obs": mask,
            "g_eff_aug": rng.normal(size=n).astype(np.float32), "g_eff": rng.normal(size=n).astype(np.float32)}
    first = np.full(n, 255, np.uint8)
    labels = [f"r{r}" for r in range(nring)]
    s = st.summarize_wide(first, data, [1, 4], [1e-3], 3, k, pairs, labels)
    pt = s["windows"]["1"]["per_ring_counts"]["no_gap_filter"]
    assert [pt["X"], pt["Y"], pt["Z"]] == want.tolist()
    assert s["windows"]["1"]["any"]["no_gap_filter"]["fail_count"] == float(bits.any(1).sum())
    assert s["windows"]["4"]["per_ring_counts"]["point"]["X"] == want[0].tolist()
    assert s["windows"]["4"]["decoded_equals_raw"]
