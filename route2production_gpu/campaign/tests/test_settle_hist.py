# -*- coding: utf-8 -*-
"""Cross-checks of campaign.settle_hist (pure CPU).

Method: synthesize two complete waves (nonzero fail_prob, accepted shots of zero failure probability,
NaN / -inf confidences, values exactly on bin edges, out-of-range values < -48 and >= 96); build the wave
files chunk by chunk with seam.bench_store.WaveReducer, and write the same chunks in global order as a per-shot run directory settle can read (the reference).

- curves: settle.sweep_prob (per shot), passed through this test's ``restrict`` (keep only the minimal tau inside each non-empty bin, tau replaced by the bin's lower edge),
  must equal settle_hist.hist_sweep's tau / n_keep / retention / fail_count / err / err_lo / err_hi / err_se
  **bitwise** (both the block-level and per_ring curves, both confidences).
- summary: written out via rollup.merge (wave-file merge -> settle_hist.write_summary); the target points equal settle._point_with_se /
  _per_ring_point (on the restricted curves) bitwise; rings and no_gap_filter allow rtol 1e-12.
- negative control: change one fail_prob value and the curve comparison must report inequality.

Usage (from the repository root): python -m pytest route2production_gpu/campaign/tests/test_settle_hist.py -q
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from route2production_gpu.campaign import common, rollup, settle_hist
from route2production_gpu.campaign.tests import synth
from route2production_gpu.config import campaign as CC
from route2production_gpu.config import defaults as D

CHUNK = 128
WAVES = ((646000007, 3, 2), (646000003, 2, 5))       # (seed, n_chunks, n_cap_hit); deliberately not seed-ascending
CURVE_KEYS = ("tau", "n_keep", "retention", "fail_count", "err", "err_lo", "err_hi", "err_se")


def _quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*a, **k)
    return rc, buf.getvalue()


def _chunk(rng: np.random.Generator) -> dict:
    """synth_chunk plus the corners this test needs: half the accepted shots with zeroed failure probability, NaN/-inf, bin edges, out-of-range values."""
    arr = synth.synth_chunk(rng, CHUNK, acc_rate=0.6, tie_grid=0.125, nan_conf=0.05)
    acc = np.flatnonzero(arr["accepted"])
    zero = acc[rng.random(acc.size) < 0.5]
    arr["fail_prob"][zero] = 0.0
    arr["fail_prob_rings"][zero] = 0.0
    for key in ("g_eff", "g_eff_aug"):
        g = arr[key]
        pick = rng.permutation(acc)[:12]
        g[pick[0:2]] = -np.inf
        g[pick[2:4]] = np.float32(-48.0)             # the lower edge of bin 1
        g[pick[4:5]] = np.float32(-48.0 - 1.0 / 64)  # bin 0 (finite, < LO)
        g[pick[5:6]] = np.float32(-1e30)
        g[pick[6:8]] = np.float32(96.0)              # the lower edge of bin 9217
        g[pick[8:9]] = np.float32(1e30)
        g[pick[9:10]] = np.float32(-3.0 / 64)        # a negative bin edge
        g[pick[10:12]] = np.float32(-1e-30)          # just below 0, hugging the bin edge (the hist_bins exact-correction path)
    # failure probabilities span 4 orders of magnitude by g_eff rank (high confidence, low failure), so TARGETS'
    # working points land inside the curve instead of at tau=-inf; f and rings share one factor, the max <= f <= sum constraint unchanged
    g = np.nan_to_num(arr["g_eff"][acc].astype(np.float64), nan=-np.inf)
    rank = np.empty(acc.size)
    rank[np.argsort(g, kind="stable")] = np.arange(acc.size) / max(acc.size - 1, 1)
    k = 10.0 ** (2.0 - 4.0 * rank)
    arr["fail_prob"][acc] = arr["fail_prob"][acc] * k
    arr["fail_prob_rings"][acc] = arr["fail_prob_rings"][acc] * k[:, None]
    return arr


def _build(root: Path):
    """-> (the reference run directory, [wave directories...], the global chunk list). Wave directories in WAVES order; the reference concatenated by ascending seed."""
    common.bootstrap_switching()
    from run.route2_magna import CHUNK_FIELDS  # noqa: PLC0415

    from route2production_gpu.seam.bench_store import WaveReducer, chunk_digest  # noqa: PLC0415
    per_wave = {}
    wave_dirs = []
    for seed, n_chunks, n_cap in WAVES:
        rng = np.random.default_rng(seed)
        red = WaveReducer(min_layer=3, fields=CHUNK_FIELDS)
        chunks = []
        for ci in range(n_chunks):
            a = _chunk(rng)
            arr = {f: a[f] for f in CHUNK_FIELDS}
            red.add(ci, arr, chunk_digest(arr, CHUNK_FIELDS), n_cap_hit=n_cap)
            chunks.append(arr)
        d = root / f"wave_{seed}"
        (d / "_work").mkdir(parents=True)
        info = red.write(d / "_work" / CC.WAVE_REDUCED_NAME)
        man = synth._manifest(seed, n_chunks * CHUNK, CHUNK)
        (d / "_work" / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        synth.stamp(d, algo=synth.synth_algo(shots_per_chunk=CHUNK), chunk=CHUNK)
        common.atomic_write_json(d / CC.WAVE_COMPLETE_MARKER, {
            "wave_id": seed - 646000000, "seed": seed,
            "chunk_digest_sha": common.chunk_digest_list_sha(info["chunk_digest"])})
        per_wave[seed] = chunks
        wave_dirs.append(d)
    ref = root / "ref"
    (ref / "chunks").mkdir(parents=True)
    allc = [c for s in sorted(per_wave) for c in per_wave[s]]
    for i, c in enumerate(allc):
        np.savez(ref / "chunks" / f"chunk_{i:06d}.npz", **c)
    man = synth._manifest(min(per_wave), len(allc) * CHUNK, CHUNK)
    (ref / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return ref, wave_dirs, allc


def restrict(cur: dict) -> dict:
    """settle per-shot curve -> the bin-edge grid: keep only the minimal tau per non-empty bin (the first in ascending tau), tau replaced by that bin's lower edge."""
    from route2production_gpu.seam.bench_store import hist_bins  # noqa: PLC0415
    b = hist_bins(cur["tau"])
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    out = {k: np.asarray(v)[first] for k, v in cur.items()}
    out["tau"] = settle_hist.bin_lower_edges()[b[first]]
    return out


def _eq_curve(a: dict, b: dict) -> list[str]:
    bad = []
    for k in CURVE_KEYS:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape or x.dtype.kind != y.dtype.kind or x.tobytes() != y.astype(x.dtype).tobytes():
            bad.append(k)
    return bad


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("settle_hist")
    ref, waves, allc = _build(root)
    roll = root / "R"
    rc, out = _quiet(rollup.merge, roll, [(str(w), None) for w in waves], do_settle=True)
    assert rc == 0, out
    settle, ac = common.settle_shared()
    data, _ = settle.load_chunks(ref)
    return {"root": root, "ref": ref, "roll": roll, "data": data, "settle": settle, "ac": ac,
            "summary": json.loads((roll / "summary.json").read_text(encoding="utf-8"))}


def _ref_curves(b):
    settle, data = b["settle"], b["data"]
    N = len(data["accepted"])
    acc = data["accepted"].astype(bool)
    f = data["fail_prob"]
    pr = np.asarray(data["fail_prob_rings"], np.float64).mean(axis=1)
    blk = {c: restrict(settle.sweep_prob(N, acc, data[c], f)) for c in settle.CONFIDENCES}
    per = {c: restrict(settle.sweep_prob(N, acc, data[c], pr)) for c in settle.CONFIDENCES}
    return blk, per


def test_fixture_covers_edge_cases(batch):
    from route2production_gpu.seam.bench_store import hist_bins  # noqa: PLC0415
    data = batch["data"]
    acc = data["accepted"].astype(bool)
    g = data["g_eff"][acc]
    bins = hist_bins(g)
    assert np.isnan(g).any() and np.isneginf(g).any()
    assert (bins == 0).any() and (bins == D.HIST_NBINS - 1).any()
    on_edge = np.isfinite(g) & (np.floor(g.astype(np.float64) * 64) == g.astype(np.float64) * 64)
    assert on_edge.sum() > 10
    f = data["fail_prob"][acc]
    assert (f == 0).sum() > 20 and (f > 0).sum() > 20


def test_curves_bitwise_vs_settle(batch):
    blk_ref, per_ref = _ref_curves(batch)
    d = settle_hist.load_rollup(batch["roll"])
    blk, per, _ = settle_hist.curves_for(d)
    assert d["N"] == len(batch["data"]["accepted"])
    for c in batch["settle"].CONFIDENCES:
        assert blk[c]["n_keep"].dtype == np.int64
        assert _eq_curve(blk[c], blk_ref[c]) == [], c
        assert _eq_curve(per[c], per_ref[c]) == [], c


def test_summary_vs_settle(batch):
    settle, data, s = batch["settle"], batch["data"], batch["summary"]
    blk_ref, per_ref = _ref_curves(batch)
    N = len(data["accepted"])
    acc = data["accepted"].astype(bool)
    na = int(acc.sum())
    rings = np.asarray(data["fail_prob_rings"], np.float64)
    assert s["N"] == N and s["tau_grid"] == settle_hist.TAU_GRID_NOTE
    assert s["n_cap_hit_total"] == sum(w[1] * w[2] for w in WAVES)
    row = s["windows"]["3"]
    assert row["hard_keep"] == na and row["hard_retention"] == na / N
    assert row["hard_retention_se"] == float(np.sqrt(na / N * (1 - na / N) / N))
    assert s["decoded_fraction"] == float(data["decoded"].mean())
    assert s["chunks_done"] == s["chunks_total"] == sum(w[1] for w in WAVES) and s["partial"] is False
    ref_ng = settle._prob_entry(data["fail_prob"][acc], N)
    got_ng = row["fail_prob"]["no_gap_filter"]
    assert got_ng["n_keep"] == ref_ng["n_keep"] and got_ng["retention"] == ref_ng["retention"]
    for k in ("fail_count", "err", "err_se"):
        assert got_ng[k] == pytest.approx(ref_ng[k], rel=1e-12, abs=0)
    n_pts = 0
    for c in settle.CONFIDENCES:
        for t in settle.TARGETS:
            for key, cons in (("point", False), ("wilson_upper", True)):
                ref = settle._point_with_se(blk_ref[c], t, cons)
                got = row["fail_prob"][c]["targets"][f"{t:.0e}"][key]
                assert got == ref, (c, t, key)
                rp = settle._per_ring_point(blk_ref[c], per_ref[c], t, cons, data[c], acc, rings)
                gp = row["per_ring_weighted"][c]["targets"][f"{t:.0e}"][key]
                if rp is None:
                    assert gp is None
                    continue
                n_pts += 1
                assert {k: v for k, v in gp.items() if k != "rings"} == \
                    {k: v for k, v in rp.items() if k != "rings"}, (c, t, key)
                np.testing.assert_allclose(gp["rings"], rp["rings"], rtol=1e-12, atol=0)
    assert n_pts > 0
    np.testing.assert_allclose(row["per_ring_weighted"]["no_gap_filter"]["rings"],
                               rings[acc].mean(axis=0), rtol=1e-12, atol=0)
    assert (batch["roll"] / "curves.csv").read_text(encoding="utf-8").startswith(
        "W,metric,confidence,tau,n_keep,total_retention,fail_count,err,err_lo95,err_hi95,err_se\n")
    assert (batch["roll"] / "_COMPLETE").exists()


def test_negative_control_one_row_changed(batch):
    """Change one fail_prob (still satisfying the ring constraints) -> the curve comparison must fail."""
    blk_ref, _ = _ref_curves(batch)
    d = settle_hist.load_rollup(batch["roll"])
    rows = d["rows"]
    f = np.asarray(rows["fail_prob"], np.float64).copy()
    rs = np.asarray(rows["fail_prob_rings"], np.float64).sum(axis=1)
    j = int(np.flatnonzero((f > 0) & (rs > f))[0])
    f[j] = 0.5 * (f[j] + rs[j])
    rows["fail_prob"] = f
    blk, _, _ = settle_hist.curves_for(d)
    assert "fail_count" in _eq_curve(blk["g_eff"], blk_ref["g_eff"])


def test_negative_control_on_disk(batch, tmp_path):
    """Change one rows_fail_prob line in a wave file and re-settle: a target point or no_gap_filter must differ from the reference."""
    import shutil
    roll2 = tmp_path / "R2"
    shutil.copytree(batch["roll"], roll2)
    tag = json.loads((roll2 / "manifest.json").read_text(encoding="utf-8"))["campaign"]["waves"][0]["tag"]
    p = roll2 / "waves" / tag / CC.WAVE_REDUCED_NAME
    with np.load(p) as z:
        a = {k: z[k] for k in z.files}
    p.unlink()                                       # hardlink: break it first, then write; the original is untouched
    f = a["rows_fail_prob"].copy()
    rs = a["rows_fail_prob_rings"].sum(axis=1)
    j = int(np.flatnonzero((f > 0) & (rs > f))[0])
    f[j] = 0.5 * (f[j] + rs[j])
    a["rows_fail_prob"] = f
    np.savez(p, **a)
    s2 = settle_hist.write_summary(roll2)
    ref = batch["summary"]["windows"]["3"]["fail_prob"]["no_gap_filter"]["fail_count"]
    got = s2["windows"]["3"]["fail_prob"]["no_gap_filter"]["fail_count"]
    assert abs(got - ref) > 1e-9 * abs(ref)


def test_refuses_inconsistent_rows(batch, tmp_path):
    """rows fail_prob below the maximal ring value -> SettleHistError (no silent settlement)."""
    import shutil
    roll2 = tmp_path / "R3"
    shutil.copytree(batch["roll"], roll2)
    tag = json.loads((roll2 / "manifest.json").read_text(encoding="utf-8"))["campaign"]["waves"][0]["tag"]
    p = roll2 / "waves" / tag / CC.WAVE_REDUCED_NAME
    with np.load(p) as z:
        a = {k: z[k] for k in z.files}
    p.unlink()
    f = a["rows_fail_prob"].copy()
    j = int(np.flatnonzero(f > 0)[0])
    f[j] = 0.0
    a["rows_fail_prob"] = f
    np.savez(p, **a)
    with pytest.raises(settle_hist.SettleHistError):
        settle_hist.write_summary(roll2)
