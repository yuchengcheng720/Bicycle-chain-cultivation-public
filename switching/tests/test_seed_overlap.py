# -*- coding: utf-8 -*-
"""Seed-interval non-overlap check when creating batches (seed_conflicts in run/run_formal.py).

A batch occupies [seed, seed + ceil(shots/chunk)). Before creating a directory, a new batch (including shard starts
and --preflight) scans the existing manifests (shard and merged directories included) under the same results root
(when the out-root is named T / Y it scans T/ and Y/ under the parent, otherwise just the out-root); on overlap it
exits 2, creates no directory, and suggests a free seed; shard / merged directories of the same base_run_id do not
count as conflicts; only batches with the same model configuration (SEED_CONFIG_KEYS) are compared, so batches with
different configurations (T vs Y, different p_init, ...) may overlap; the preflight records conflicts in problems;
--allow-seed-overlap skips the check.
Existing batches are faked with hand-written minimal manifests (params and the shard section only); a single case
really runs a small batch. Tests write only tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path

from run import run_formal as rf

BASE1 = ["--route", "1", "--shots", "400", "--chunk", "200", "--workers", "1"]
#: model configuration of a BASE1 batch (used by both the faked manifests and direct seed_conflicts calls, so they
#: count as "same configuration")
CFG = {k: v for k, v in rf.make_params(rf.build_arg_parser().parse_args(BASE1 + ["--seed", "1"]), Path("x")).items()
       if k in rf.SEED_CONFIG_KEYS}


def _P(**kw) -> dict:
    return {**CFG, **kw}


def _fake(root: Path, name: str, seed: int, shots: int, chunk: int, shard_base: str | None = None,
          merged_base: str | None = None, cfg: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    man = {"run_id": name, "params": {**(CFG if cfg is None else cfg), "seed": seed, "shots": shots, "chunk": chunk}}
    if shard_base is not None:
        man["shard"] = {"base_run_id": shard_base, "index": 0, "count": 3}
    if merged_base is not None:
        man["sharded"] = {"base_run_id": merged_base}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


def test_interval_and_scan_roots(tmp_path):
    assert rf.seed_interval({"seed": 10, "shots": 1001, "chunk": 100}) == (10, 21)
    assert rf.seed_scan_roots(tmp_path / "results" / "T") == [tmp_path / "results" / "T", tmp_path / "results" / "Y"]
    assert rf.seed_scan_roots(tmp_path / "x") == [tmp_path / "x"]
    root = tmp_path / "results"
    _fake(root / "T", "a", 100, 1000, 100)                 # [100, 110)
    _fake(root / "Y", "y", 120, 500, 100)                  # [120, 125)
    (root / "T" / "junk").mkdir()                          # no manifest: skipped
    (root / "T" / "bad").mkdir()
    (root / "T" / "bad" / "manifest.json").write_text("{not json", encoding="utf-8")
    P = _P(seed=105, shots=1000, chunk=100)         # [105, 115)
    conf, free = rf.seed_conflicts(root / "T", P, "new")
    assert len(conf) == 1 and "[100, 110)" in conf[0] and free == 110      # [110, 120) misses [120, 125)
    conf, free = rf.seed_conflicts(root / "Y", _P(seed=121, shots=100, chunk=100), "new")
    assert len(conf) == 1 and free == 125
    assert rf.seed_conflicts(root / "T", _P(seed=110, shots=1000, chunk=100), "new") == ([], 110)
    assert rf.seed_conflicts(root / "T", _P(seed=125, shots=10, chunk=1), "new") == ([], 125)
    assert rf.seed_conflicts(root / "T", _P(seed=105, shots=1600, chunk=100), "new")[1] == 125   # 16 chunks: skips
                                                                                                 # both intervals
    # other roots are not scanned
    assert rf.seed_conflicts(tmp_path / "elsewhere", P, "new") == ([], 105)


def test_same_base_run_id_shards_not_conflict(tmp_path):
    root = tmp_path / "T"
    _fake(root, "b_shard0of3", 7, 900, 100, shard_base="b")
    _fake(root, "b", 7, 900, 100, merged_base="b")
    P = _P(seed=7, shots=900, chunk=100)
    assert rf.seed_conflicts(root, P, "b") == ([], 7)
    conf, free = rf.seed_conflicts(root, P, "c")
    assert len(conf) == 2 and free == 16


def test_main_aborts_on_overlap_without_creating_dir(tmp_path, capsys):
    out = tmp_path / "results" / "T"
    _fake(tmp_path / "results" / "Y", "old_y", 50, 1000, 100)          # [50, 60), counts even under Y/
    assert rf.main(BASE1 + ["--seed", "55", "--out-root", str(out), "--run-id", "new"]) == 2
    msg = capsys.readouterr().out
    assert "seed interval" in msg and "--seed 60" in msg and not (out / "new").exists()


def test_preflight_records_overlap_and_allow_flag(tmp_path):
    out = tmp_path / "T"
    _fake(out, "pilot", 1, 400, 100)                                   # [1, 5)
    argv = BASE1 + ["--seed", "3", "--out-root", str(out), "--run-id", "b", "--shard", "0/2"]
    f = tmp_path / "fp.json"
    assert rf.main(argv + ["--preflight", "--preflight-out", str(f)]) == 2
    fp = json.loads(f.read_text(encoding="utf-8"))
    assert any("seed interval" in x for x in fp["problems"]) and not (out / "b_shard0of2").exists()
    f2 = tmp_path / "fp2.json"
    assert rf.main(argv + ["--allow-seed-overlap", "--preflight", "--preflight-out", str(f2)]) == 0
    assert json.loads(f2.read_text(encoding="utf-8"))["digest"] == fp["digest"]   # the flag does not enter the identity


def test_real_run_then_overlap_rejected(tmp_path, capsys):
    """Really run a small batch, then create a second batch with an overlapping seed -> exit 2; shards of the same
    base (the other piece) being unaffected is covered by the faked cases above."""
    out = tmp_path / "o"
    assert rf.main(BASE1 + ["--seed", "11", "--out-root", str(out), "--run-id", "first"]) == 0   # [11, 13)
    assert rf.main(BASE1 + ["--seed", "12", "--out-root", str(out), "--run-id", "second"]) == 2
    assert "--seed 13" in capsys.readouterr().out and not (out / "second").exists()
    assert rf.main(BASE1 + ["--seed", "13", "--out-root", str(out), "--run-id", "second"]) == 0


def test_different_config_not_conflict(tmp_path):
    """Overlapping seeds with different model configurations (noise, state, p_init) are not conflicts; only
    same-configuration batches are blocked."""
    root = tmp_path / "results"
    _fake(root / "T", "atom", 100, 1000, 100, cfg={**CFG, "noise": "atom"})
    _fake(root / "Y", "y", 100, 1000, 100, cfg={**CFG, "state": "Y"})
    _fake(root / "T", "pinit", 100, 1000, 100, cfg={**CFG, "p_init": 1e-9})
    assert rf.seed_conflicts(root / "T", _P(seed=100, shots=1000, chunk=100), "new") == ([], 100)
    _fake(root / "T", "pilot", 105, 1000, 100)
    conf, free = rf.seed_conflicts(root / "T", _P(seed=100, shots=1000, chunk=100), "new")
    assert len(conf) == 1 and "pilot" in conf[0] and free == 115
