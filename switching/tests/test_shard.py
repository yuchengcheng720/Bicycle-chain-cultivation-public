# -*- coding: utf-8 -*-
"""run_formal multi-node sharding (--shard K/N [--shard-weights], --merge).

1. Partitioning rules: equal / weighted, N not dividing, pairwise disjoint with a complete union; argument parsing
   and rejections (K >= N, wrong weight count, non-positive, more shards than chunks);
2. route 1: one small batch run single-machine vs split into 3 shards (workers 2/1/2, one of them serial; weights
   2,1,1; a short last chunk), each run separately, copied elsewhere (simulating a non-shared filesystem) and then
   merged -> every chunk array bit-identical, summary (except timing) and curves.csv byte-identical; merging two
   shards first -> partial (missing index ranges listed), no _COMPLETE; merging the same shard twice changes
   nothing; all shards merged -> _COMPLETE; merging again after completion = no-op;
3. rejections: manifest mismatch (params / partition plan) -> nothing written; same index with different content,
   corrupt chunk, out-of-range chunk -> error, no _COMPLETE; the target directory being a normal run -> rejected; a
   merged directory cannot --resume;
4. shard resume: only the shard's own missing chunks are refilled, bit-identical to the original values;
   --shard-weights differing from the manifest -> rejected; --shard differing -> rejected; an existing directory
   without --resume -> rejected;
5. route 2 T (magna, l=2 single small case) and route 2 Y (H3p2 r2): split into 3 shards and merged == single
   machine (except the per-shot timing fields of the T version).
6. pre-start preflight: --preflight writes only the fingerprint and creates no directory; digest = the digest of the
   actually started shard manifest (routes 1, 2 T, 2 Y); --preflight-compare passes in the same environment, and
   with differing numpy / relay_bp_bc / python versions -> exit 2 with every key reported (the same function as
   merge); missing shards / duplicate shard indices / weight mismatch / hand-edited identity -> exit 2;
   --expect-fingerprint mismatch (digest or fingerprint JSON) -> exit 2 before creating the directory, with the same
   gate on resume; three preflight-passing shards run with --expect-fingerprint and merged == single machine.
Tests write only tmp_path and never touch results/. Multi-worker cases use 2 workers at most.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from run import run_formal as rf

SEED = 20261025
# 850 shots, chunk 100 -> 9 chunks with a 50-shot last chunk; weights 2,1,1 -> index ranges [0,5) [5,7) [7,9)
# the single-machine and sharded batches intentionally share one seed under the same tmp root (bitwise
# reconciliation) => --allow-seed-overlap (seed-interval checks live in test_seed_overlap.py)
BASE1 = ["--route", "1", "--shots", "850", "--chunk", "100", "--seed", str(SEED), "--allow-seed-overlap"]
W1 = "2,1,1"
WORKERS1 = ("2", "1", "2")


def _chunks(run_dir: Path) -> dict:
    return {f.name: rf.load_chunk_arrays(f) for f in sorted((run_dir / "chunks").glob("chunk_*.npz"))}


def _same_chunks(a: dict, b: dict, skip=()) -> None:
    assert a.keys() == b.keys()
    for name in a:
        assert set(a[name]) == set(b[name]), name
        for k in a[name]:
            if k in skip:
                continue
            x, y = a[name][k], b[name][k]
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (name, k)


def _summary(run_dir: Path) -> dict:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    s.pop("timing")
    return s


def _mtimes(run_dir: Path) -> dict:
    return {f.name: f.stat().st_mtime_ns for f in (run_dir / "chunks").glob("*.npz")}


# ---------------------------------------------------------------------------------------------
# 1. Partitioning rules
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_chunks,weights,want", [
    (9, ["1", "1", "1"], [[0, 3], [3, 6], [6, 9]]),
    (10, ["1", "1", "1"], [[0, 3], [3, 7], [7, 10]]),
    (9, ["2", "1", "1"], [[0, 5], [5, 7], [7, 9]]),
    (1000, ["64", "32", "48"], [[0, 444], [444, 667], [667, 1000]]),
    (7, ["1"], [[0, 7]]),
])
def test_shard_ranges_examples(n_chunks, weights, want):
    assert rf.shard_ranges(n_chunks, weights) == want


def test_shard_ranges_disjoint_and_complete():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n_sh = int(rng.integers(1, 9))
        n = int(rng.integers(n_sh, 500))
        ws = [str(int(x)) for x in rng.integers(1, 100, n_sh)] if rng.random() < 0.7 else ["1"] * n_sh
        try:
            rs = rf.shard_ranges(n, ws)
        except ValueError:                       # with very unequal weights a range can be empty: reject rather
            continue                             # than emit an empty shard
        assert len(rs) == n_sh and rs[0][0] == 0 and rs[-1][1] == n
        assert all(lo < hi for lo, hi in rs) and all(rs[k][1] == rs[k + 1][0] for k in range(n_sh - 1))
        idx = [i for lo, hi in rs for i in range(lo, hi)]
        assert idx == list(range(n))             # contiguous ranges: complete union, no overlap
        if len(set(ws)) == 1:                    # equal weights: range lengths differ by <= 1
            lens = [hi - lo for lo, hi in rs]
            assert max(lens) - min(lens) <= 1


def test_shard_parse_and_plan():
    assert rf.parse_shard("2/3") == (2, 3) and rf.parse_shard(" 0 / 1 ") == (0, 1)
    for bad in ("3/3", "-1/3", "1", "a/b", "1/0"):
        with pytest.raises(ValueError):
            rf.parse_shard(bad)
    assert rf.parse_shard_weights(None, 3) == ["1", "1", "1"]
    assert rf.parse_shard_weights("64, 32,48", 3) == ["64", "32", "48"]
    assert rf.parse_shard_weights("1.5,0.5", 2) == ["3/2", "1/2"]
    for bad in ("1,2", "1,0,1", "1,-1,1", "x,1,1"):
        with pytest.raises(ValueError):
            rf.parse_shard_weights(bad, 3)
    assert rf.normalized_weights(["2", "1", "1"]) == rf.normalized_weights(["4", "2", "2"])
    assert rf.normalized_weights(["2", "1", "1"]) != rf.normalized_weights(["1", "1", "1"])
    with pytest.raises(ValueError):
        rf.shard_ranges(2, ["1", "1", "1"])      # more shards than chunks
    plan = rf.shard_plan(850, 100, ["2", "1", "1"], "b")
    assert plan == {"count": 3, "weights": ["2", "1", "1"], "ranges": [[0, 5], [5, 7], [7, 9]], "n_chunks": 9,
                    "chunk": 100, "last_chunk_shots": 50, "shots": 850, "base_run_id": "b"}
    assert rf.chunk_ranges([0, 1, 2, 5, 7, 8]) == [[0, 3], [5, 6], [7, 9]] and rf.chunk_ranges([]) == []


def test_shard_cli_rejections(tmp_path, capsys):
    out = tmp_path / "out"
    base = BASE1 + ["--out-root", str(out), "--workers", "1"]
    for extra in (["--shard-weights", "1,1"], ["--shard", "3/3"], ["--shard", "0/2", "--shard-weights", "1,1,1"],
                  ["--shard", "0/20"], ["--shard", "0/2", "--baseline"]):
        assert rf.main(base + extra) == 2, extra
    assert not out.exists()


# ---------------------------------------------------------------------------------------------
# 2. route 1: single machine == 3 shards merged
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def route1_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("shard_r1")
    assert rf.main(BASE1 + ["--out-root", str(root), "--run-id", "single", "--workers", "1"]) == 0
    for k, w in enumerate(WORKERS1):
        assert rf.main(BASE1 + ["--out-root", str(root), "--run-id", "b", "--shard", f"{k}/3",
                                "--shard-weights", W1, "--workers", w]) == 0
    return root


def test_route1_shards_layout(route1_runs):
    single = route1_runs / "single"
    man = json.loads((single / "manifest.json").read_text(encoding="utf-8"))
    assert "shard" not in man and "sharded" not in man and not (single / "shards").exists()      # single-machine
                                                                                                 # batch unchanged
    for k, (lo, hi) in enumerate([[0, 5], [5, 7], [7, 9]]):
        d = route1_runs / f"b_shard{k}of3"
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert m["run_id"] == d.name and m["workers"] == int(WORKERS1[k]) and m["env"]["node"]
        sh = m["shard"]
        assert (sh["index"], sh["count"], sh["range"], sh["base_run_id"]) == (k, 3, [lo, hi], "b")
        assert sh["ranges"] == [[0, 5], [5, 7], [7, 9]] and sh["weights"] == ["2", "1", "1"]
        assert (sh["n_chunks"], sh["chunk"], sh["last_chunk_shots"], sh["shots"]) == (9, 100, 50, 850)
        assert sorted(int(f.stem.split("_")[1]) for f in (d / "chunks").glob("chunk_*.npz")) == list(range(lo, hi))
        assert not (d / "_COMPLETE").exists() and not (d / "summary.json").exists()
        log = (d / "run.log").read_text(encoding="utf-8")
        assert f"[shard {k}/3]" in log and "shard complete" in log
        assert len((d / "timing.jsonl").read_text(encoding="utf-8").splitlines()) == hi - lo


def test_route1_merge_partial_then_complete(route1_runs, tmp_path, capsys):
    single = route1_runs / "single"
    back = tmp_path / "back"                     # non-shared FS: shard directories copied back elsewhere on this
                                                 # machine, then merged
    for k in range(3):
        shutil.copytree(route1_runs / f"b_shard{k}of3", back / f"b_shard{k}of3")
    total = tmp_path / "merged" / "b"
    sh = [back / f"b_shard{k}of3" for k in range(3)]

    # merge two shards first -> partial
    assert rf.main(["--merge", str(total), str(sh[0]), str(sh[1])]) == 0
    assert not (total / "_COMPLETE").exists()
    s = json.loads((total / "summary.json").read_text(encoding="utf-8"))
    assert s["partial"] and s["merge"]["missing_chunk_ranges"] == [[7, 9]] and s["merge"]["missing_chunks"] == 2
    assert s["merge"]["merged_shards"] == [0, 1]
    assert "[7, 9]" in capsys.readouterr().out
    tman = json.loads((total / "manifest.json").read_text(encoding="utf-8"))
    assert tman["sharded"]["merged"] == [0, 1] and "workers" not in tman and "shard" not in tman
    assert tman["params"]["run_dir"] == str(total) and "node" not in tman["env"]
    assert sorted(f.name for f in (total / "shards").iterdir()) == sorted(
        f"shard{k}of3.{x}" for k in (0, 1) for x in ("manifest.json", "run.log", "timing.jsonl"))
    with pytest.raises(SystemExit):              # the merge entry needs at least one shard directory
        rf.main(["--merge", str(total)])

    # merge the same shard again: chunks untouched, summary unchanged
    m0, s0 = _mtimes(total), _summary(total)
    assert rf.main(["--merge", str(total), str(sh[0])]) == 0
    assert _mtimes(total) == m0 and _summary(total) == s0 and not (total / "_COMPLETE").exists()

    # merge in the 3rd shard -> complete
    assert rf.main(["--merge", str(total), str(sh[2])]) == 0
    assert (total / "_COMPLETE").exists()
    _same_chunks(_chunks(single), _chunks(total))
    st, ss = _summary(total), _summary(single)
    assert st == ss and not st["partial"] and st["N"] == 850 and "merge" not in st
    assert (total / "curves.csv").read_bytes() == (single / "curves.csv").read_bytes()
    tim = json.loads((total / "summary.json").read_text(encoding="utf-8"))["timing"]
    assert tim["chunks"] == 9 and tim["shots"] == 850 and len(tim["timing_sources"]) == 3
    assert "timing_sources" not in json.loads((single / "summary.json").read_text(encoding="utf-8"))["timing"]
    assert json.loads((total / "manifest.json").read_text(encoding="utf-8"))["sharded"]["merged"] == [0, 1, 2]
    # merging again after completion = no-op; a merged directory cannot resume; --summarize works as usual
    m1 = _mtimes(total)
    assert rf.main(["--merge", str(total), *map(str, sh)]) == 0 and _mtimes(total) == m1
    assert rf.main(["--resume", str(total), "--workers", "1"]) == 2
    assert rf.main(["--summarize", str(total)]) == 0 and _summary(total) == ss
    # shard directories kept as-is (merge only copies)
    assert all(len(list((d / "chunks").glob("*.npz"))) > 0 for d in sh)


# ---------------------------------------------------------------------------------------------
# 3. Rejections
# ---------------------------------------------------------------------------------------------
def _copy_shard(route1_runs, tmp_path, k, name=None) -> Path:
    d = tmp_path / (name or f"b_shard{k}of3")
    shutil.copytree(route1_runs / f"b_shard{k}of3", d)
    return d


def _edit_manifest(d: Path, fn) -> None:
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    fn(m)
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


@pytest.mark.parametrize("what", ["seed", "weights", "code_sha", "relay_kwargs", "not_shard"])
def test_merge_manifest_mismatch_writes_nothing(route1_runs, tmp_path, what):
    s0 = _copy_shard(route1_runs, tmp_path, 0)
    s1 = _copy_shard(route1_runs, tmp_path, 1)
    edits = {"seed": lambda m: m["params"].__setitem__("seed", SEED + 1),
             "weights": lambda m: m["shard"].__setitem__("weights", ["1", "1", "1"]),
             "code_sha": lambda m: m["code_sha256"].__setitem__("switching/run/settle.py", "0" * 64),
             "relay_kwargs": lambda m: m["params"]["relay_kwargs"].__setitem__("num_sets", 400),
             "not_shard": lambda m: m.pop("shard")}
    _edit_manifest(s1, edits[what])
    total = tmp_path / "total"
    assert rf.main(["--merge", str(total), str(s0), str(s1)]) == 2
    assert not total.exists()


def test_merge_conflict_corrupt_outside(route1_runs, tmp_path, capsys):
    s0 = _copy_shard(route1_runs, tmp_path, 0)
    total = tmp_path / "total"
    assert rf.main(["--merge", str(total), str(s0)]) == 0 and not (total / "_COMPLETE").exists()
    # same index, different array content -> error
    bad = _copy_shard(route1_runs, tmp_path, 0, "bad0")
    f = bad / "chunks" / "chunk_000002.npz"
    a = rf.load_chunk_arrays(f)
    a["first_layer"] = a["first_layer"].copy()
    a["first_layer"][0] ^= 1
    np.savez_compressed(f, **a)
    capsys.readouterr()
    assert rf.main(["--merge", str(total), str(bad)]) == 2
    assert "chunk_000002.npz" in capsys.readouterr().out and not (total / "_COMPLETE").exists()
    # same index, identical arrays but different npz bytes (recompressed, different zip timestamps) -> treated as
    # consistent
    same = _copy_shard(route1_runs, tmp_path, 0, "same0")
    f = same / "chunks" / "chunk_000003.npz"
    np.savez_compressed(f, **rf.load_chunk_arrays(f))
    assert rf.main(["--merge", str(total), str(same)]) == 0
    # corrupt chunk (unreadable) -> error; good ones still copied, no _COMPLETE
    s1 = _copy_shard(route1_runs, tmp_path, 1)
    (s1 / "chunks" / "chunk_000006.npz").write_bytes(b"not a zip")
    assert rf.main(["--merge", str(total), str(s1)]) == 2
    assert "chunk_000006.npz" in capsys.readouterr().out
    assert (total / "chunks" / "chunk_000005.npz").exists() and not (total / "chunks" / "chunk_000006.npz").exists()
    # out-of-range chunk (index 0 appears in shard 2's directory) -> error
    s2 = _copy_shard(route1_runs, tmp_path, 2)
    shutil.copyfile(s0 / "chunks" / "chunk_000000.npz", s2 / "chunks" / "chunk_000000.npz")
    assert rf.main(["--merge", str(total), str(s2)]) == 2
    assert "chunk_000000.npz" in capsys.readouterr().out and not (total / "_COMPLETE").exists()
    # wrong sample count (truncated last chunk) -> error
    s2b = _copy_shard(route1_runs, tmp_path, 2, "s2b")
    f = s2b / "chunks" / "chunk_000008.npz"
    np.savez_compressed(f, **{k: v[:10] for k, v in rf.load_chunk_arrays(f).items()})
    assert rf.main(["--merge", str(total), str(s2b)]) == 2
    assert not (total / "_COMPLETE").exists()
    # after fixing, merging the rest -> complete, bit-identical to the single-machine run
    s1 = _copy_shard(route1_runs, tmp_path, 1, "s1fixed")
    s2 = _copy_shard(route1_runs, tmp_path, 2, "s2fixed")
    assert rf.main(["--merge", str(total), str(s1), str(s2)]) == 0 and (total / "_COMPLETE").exists()
    _same_chunks(_chunks(route1_runs / "single"), _chunks(total))


def test_merge_into_normal_run_rejected(route1_runs, tmp_path):
    single = tmp_path / "single"
    shutil.copytree(route1_runs / "single", single)
    before = _mtimes(single)
    assert rf.main(["--merge", str(single), str(_copy_shard(route1_runs, tmp_path, 0))]) == 2
    assert _mtimes(single) == before and not (single / "shards").exists()
    s0 = _copy_shard(route1_runs, tmp_path, 1, "x")
    assert rf.main(["--merge", str(s0), str(s0)]) == 2          # a shard directory cannot be its own merge target


# ---------------------------------------------------------------------------------------------
# 4. Shard resume
# ---------------------------------------------------------------------------------------------
def test_shard_resume(route1_runs, tmp_path, capsys):
    d = _copy_shard(route1_runs, tmp_path, 0)
    _edit_manifest(d, lambda m: m["params"].__setitem__("run_dir", str(d)))
    orig = _chunks(d)
    (d / "chunks" / "chunk_000003.npz").unlink()
    before = _mtimes(d)
    capsys.readouterr()
    assert rf.main(["--resume", str(d), "--workers", "1", "--shard-weights", "1,1,1"]) == 2     # differs from the
                                                                                                 # manifest
    assert "--shard-weights" in capsys.readouterr().out
    assert rf.main(["--resume", str(d), "--workers", "1", "--shard", "1/3"]) == 2
    assert rf.main(["--resume", str(d), "--workers", "1", "--shard", "0/4"]) == 2
    assert not (d / "chunks" / "chunk_000003.npz").exists()
    assert rf.main(["--resume", str(d), "--workers", "1", "--shard", "0/3", "--shard-weights", W1]) == 0
    after = _mtimes(d)
    assert set(after) - set(before) == {"chunk_000003.npz"} and all(after[k] == before[k] for k in before)
    _same_chunks(orig, _chunks(d))
    assert not (d / "_COMPLETE").exists() and not (d / "summary.json").exists()
    assert "shard complete" in capsys.readouterr().out
    # an existing shard directory started again without --resume -> rejected
    assert rf.main(BASE1 + ["--out-root", str(tmp_path), "--run-id", "b", "--shard", "0/3", "--shard-weights", W1,
                            "--workers", "1"]) == 2
    # a normal run resumed with --shard -> rejected
    single = tmp_path / "single"
    shutil.copytree(route1_runs / "single", single)
    (single / "_COMPLETE").unlink()
    assert rf.main(["--resume", str(single), "--workers", "1", "--shard", "0/3"]) == 2
    # a hand-edited partition plan (manifest no longer matches the weights recomputation) -> resume rejected
    _edit_manifest(d, lambda m: m["shard"].__setitem__("range", [0, 4]))
    assert rf.main(["--resume", str(d), "--workers", "1"]) == 2


# ---------------------------------------------------------------------------------------------
# 5. route 2 T (magna) and Y (stim)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def magna_ok():
    pytest.importorskip("magna")
    from run import route2_magna as r2
    ver, _, err = r2.magna_installed()
    if err is not None or ver != r2.EXPECTED_MAGNA_VERSION:
        pytest.skip(f"magna patched build not in place: {ver} {err}")


def _shard_vs_single(tmp_path, base, workers, skip=()):
    assert rf.main(base + ["--out-root", str(tmp_path), "--run-id", "single", "--workers", "1"]) == 0
    dirs = []
    for k, w in enumerate(workers):
        assert rf.main(base + ["--out-root", str(tmp_path), "--run-id", "b", "--shard", f"{k}/3",
                               "--workers", w]) == 0
        dirs.append(str(tmp_path / f"b_shard{k}of3"))
    total = tmp_path / "merged"
    assert rf.main(["--merge", str(total), *dirs]) == 0 and (total / "_COMPLETE").exists()
    single = tmp_path / "single"
    _same_chunks(_chunks(single), _chunks(total), skip)
    assert _summary(total) == _summary(single)
    return total


def test_route2_t_shards_match_single(tmp_path, magna_ok):
    from run import route2_magna as r2
    base = ["--route", "2", "--check", "single", "--l", "2", "--rounds", "2", "--shots", "400", "--chunk", "100",
            "--seed", "7", "--allow-seed-overlap"]
    total = _shard_vs_single(tmp_path, base, ("1", "2", "1"), r2.NONDETERMINISTIC_FIELDS)
    assert rf.nondeterministic_fields(json.loads((total / "manifest.json").read_text(encoding="utf-8"))["params"]) \
        == r2.NONDETERMINISTIC_FIELDS
    assert json.loads((total / "summary.json").read_text(encoding="utf-8"))["timing"]["chunks"] == 4


def test_route2_y_shards_match_single(tmp_path):
    base = ["--route", "2", "--state", "Y", "--rounds", "2", "--shots", "900", "--chunk", "300", "--seed", "5",
            "--allow-seed-overlap"]
    _shard_vs_single(tmp_path, base, ("1", "1", "1"))


# ---------------------------------------------------------------------------------------------
# 6. Pre-start preflight: --preflight / --preflight-compare / --expect-fingerprint
# ---------------------------------------------------------------------------------------------
def _preflight(tmp_path, k, out, fp_dir, workers="1", extra=()):
    f = fp_dir / f"fp{k}.json"
    rc = rf.main(BASE1 + ["--out-root", str(out), "--run-id", "b", "--shard", f"{k}/3", "--shard-weights", W1,
                          "--workers", workers, "--preflight", "--preflight-out", str(f), *extra])
    return rc, f


def _digest_from_output(text: str) -> str:
    # wording-independent parse: the common digest is the first standalone 16-hex token in the compare output
    return re.search(r"\b[0-9a-f]{16}\b", text).group()


def _rewrite_fp(src: Path, dst: Path, fn) -> Path:
    fp = json.loads(src.read_text(encoding="utf-8"))
    fn(fp)
    fp["digest"] = rf.identity_digest(fp["identity"])           # simulate another real machine: the digest is
                                                                 # computed from its own identity
    dst.write_text(json.dumps(fp, ensure_ascii=False), encoding="utf-8")
    return dst


@pytest.fixture(scope="module")
def preflights(tmp_path_factory, route1_runs):
    root = tmp_path_factory.mktemp("preflight")
    out, fps = root / "out", root / "fps"
    fps.mkdir()
    files = []
    for k, w in enumerate(WORKERS1):
        rc, f = _preflight(root, k, out, fps, w)
        assert rc == 0
        files.append(f)
    assert not out.exists()                                    # preflight creates no directories
    return root, out, files


def test_preflight_writes_fingerprint_only(preflights, route1_runs):
    root, out, files = preflights
    fp = json.loads(files[1].read_text(encoding="utf-8"))
    assert fp["kind"] == rf.PREFLIGHT_KIND and fp["ready"] and fp["problems"] == []
    assert fp["shard"] == {"index": 1, "count": 3, "range": [5, 7]} and fp["run_dir"] == str(out / "b_shard1of3")
    ni = fp["node_info"]
    assert ni["workers"] == 1 and ni["cpu_count"] and ni["node"]
    assert fp["digest"] == rf.identity_digest(fp["identity"]) and len(fp["digest"]) == 16
    assert set(fp["identity"]) >= {"params", "circuit", "code_sha256", "relay", "relay_kwargs", "env", "shard_plan"}
    assert "run_dir" not in fp["identity"]["params"] and "node" not in fp["identity"]["env"]
    assert set(fp["identity"]["env"]) == set(rf.ENV_CHECK_KEYS)
    # equals the digest computed from the actually started shard's manifest (different out-root, different workers)
    for k in range(3):
        m = json.loads((route1_runs / f"b_shard{k}of3" / "manifest.json").read_text(encoding="utf-8"))
        assert rf.identity_digest(rf.shard_identity(m)) == fp["digest"]


def test_preflight_default_path(tmp_path, monkeypatch):
    import platform
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    assert rf.main(BASE1 + ["--out-root", str(out), "--run-id", "b", "--shard", "2/3", "--workers", "1",
                            "--preflight"]) == 0
    files = list(tmp_path.glob("preflight_b_shard2of3_*.json"))
    assert len(files) == 1 and platform.node().split(".")[0] in files[0].name and not out.exists()


def test_preflight_compare_ok_then_sharded_run_and_merge(preflights, tmp_path, capsys, route1_runs):
    root, out, files = preflights
    capsys.readouterr()
    assert rf.main(["--preflight-compare", *map(str, files)]) == 0
    dig = _digest_from_output(capsys.readouterr().out)
    assert dig == json.loads(files[0].read_text(encoding="utf-8"))["digest"]
    # the 3 preflight-passing shards really start with --expect-fingerprint (one gets the fingerprint JSON path)
    # -> merge succeeds and matches the single-machine run bit for bit
    run_out = tmp_path / "run"
    for k, w in enumerate(WORKERS1):
        expect = str(files[0]) if k == 2 else dig
        assert rf.main(BASE1 + ["--out-root", str(run_out), "--run-id", "b", "--shard", f"{k}/3", "--shard-weights", W1,
                                "--workers", w, "--expect-fingerprint", expect]) == 0
    total = tmp_path / "merged"
    assert rf.main(["--merge", str(total), *(str(run_out / f"b_shard{k}of3") for k in range(3))]) == 0
    assert (total / "_COMPLETE").exists()
    _same_chunks(_chunks(route1_runs / "single"), _chunks(total))
    assert _summary(total) == _summary(route1_runs / "single")


@pytest.mark.parametrize("key,value", [("numpy", "0.0.0"), ("relay_bp_bc", "0.0.0+fake"), ("python", "3.12.0")])
def test_preflight_compare_env_mismatch(preflights, tmp_path, capsys, key, value):
    _, _, files = preflights
    fake = _rewrite_fp(files[1], tmp_path / "fake1.json", lambda fp: fp["identity"]["env"].__setitem__(key, value))
    capsys.readouterr()
    assert rf.main(["--preflight-compare", str(files[0]), str(fake), str(files[2])]) == 2
    out = capsys.readouterr().out
    line = [x for x in out.splitlines() if x.strip().startswith(f"env.{key}:")]
    assert len(line) == 1 and value in line[0] and "fake1.json" in line[0] and "fp0.json" in line[0]
    # the same identities fed to the merge check function: likewise rejected (preflight and merge share one key set)
    ents = [(f.name, json.loads(f.read_text(encoding="utf-8"))["identity"],
             json.loads(f.read_text(encoding="utf-8"))["shard"]) for f in (files[0], fake)]
    assert any(x.startswith(f"env.{key}:") for x in rf.check_shard_identities(ents))


def test_preflight_compare_coverage_and_tamper(preflights, tmp_path, capsys):
    _, _, files = preflights
    capsys.readouterr()
    assert rf.main(["--preflight-compare", str(files[0]), str(files[2])]) == 2          # shard 1 missing
    assert "[1]" in capsys.readouterr().out
    dup = tmp_path / "dup0.json"
    shutil.copyfile(files[0], dup)
    assert rf.main(["--preflight-compare", str(files[0]), str(dup), *map(str, files[1:])]) == 2
    assert "[0]" in capsys.readouterr().out          # duplicate shard indices
    # weights and N inconsistent (faked count) -> recomputed partition plan mismatch
    bad = _rewrite_fp(files[1], tmp_path / "badplan.json",
                      lambda fp: fp["identity"]["shard_plan"].__setitem__("weights", ["1", "1", "1"]))
    assert rf.main(["--preflight-compare", str(files[0]), str(bad), str(files[2])]) == 2
    assert "shard_plan.weights" in capsys.readouterr().out
    # identity hand-edited without updating the digest -> reported
    fp = json.loads(files[2].read_text(encoding="utf-8"))
    fp["identity"]["params"]["seed"] += 1
    t = tmp_path / "tamper.json"
    t.write_text(json.dumps(fp), encoding="utf-8")
    assert rf.main(["--preflight-compare", str(files[0]), str(files[1]), str(t)]) == 2
    out = capsys.readouterr().out
    assert "digest" in out and "params.seed" in out


def test_preflight_not_ready(route1_runs, tmp_path, capsys):
    f = tmp_path / "fp.json"
    capsys.readouterr()
    assert rf.main(BASE1 + ["--out-root", str(route1_runs), "--run-id", "b", "--shard", "0/3", "--shard-weights", W1,
                            "--workers", "1", "--preflight", "--preflight-out", str(f)]) == 2
    assert "--resume" in capsys.readouterr().out
    fp = json.loads(f.read_text(encoding="utf-8"))
    assert not fp["ready"] and "already exists" in fp["problems"][0] and fp["digest"]
    assert rf.main(["--preflight-compare", str(f)]) == 2
    # --preflight / --expect-fingerprint without --shard -> rejected; --resume with --preflight -> rejected
    assert rf.main(BASE1 + ["--out-root", str(tmp_path / "o"), "--workers", "1", "--preflight"]) == 2
    assert rf.main(BASE1 + ["--out-root", str(tmp_path / "o"), "--workers", "1", "--expect-fingerprint", "0" * 16]) == 2
    assert rf.main(["--resume", str(route1_runs / "b_shard0of3"), "--preflight"]) == 2
    assert not (tmp_path / "o").exists()
    # the preflight fingerprint's directory does not exist -> rejected (preflight creates no directories)
    assert rf.main(BASE1 + ["--out-root", str(tmp_path / "o"), "--run-id", "b", "--shard", "0/3", "--workers", "1",
                            "--preflight", "--preflight-out", str(tmp_path / "nodir" / "fp.json")]) == 2
    assert not (tmp_path / "nodir").exists()


def test_expect_fingerprint_mismatch(preflights, tmp_path, capsys):
    _, _, files = preflights
    out = tmp_path / "out"
    base = BASE1 + ["--out-root", str(out), "--run-id", "b", "--shard", "0/3", "--shard-weights", W1, "--workers", "1"]
    capsys.readouterr()
    assert rf.main(base + ["--expect-fingerprint", "0123456789abcdef"]) == 2
    msg = capsys.readouterr().out
    assert "--preflight-compare" in msg and "digest" in msg and not out.exists()
    fake = _rewrite_fp(files[0], tmp_path / "fake.json", lambda fp: fp["identity"]["env"].__setitem__("numpy", "0.0.0"))
    assert rf.main(base + ["--expect-fingerprint", str(fake)]) == 2
    msg = capsys.readouterr().out
    assert "env.numpy:" in msg and not out.exists()
    # a different-seed command + the correct batch's digest -> rejected
    dig = json.loads(files[0].read_text(encoding="utf-8"))["digest"]
    other = [x if x != str(SEED) else str(SEED + 1) for x in base]
    assert rf.main(other + ["--expect-fingerprint", dig]) == 2 and not out.exists()


def test_expect_fingerprint_on_resume(preflights, route1_runs, tmp_path):
    _, _, files = preflights
    dig = json.loads(files[0].read_text(encoding="utf-8"))["digest"]
    d = _copy_shard(route1_runs, tmp_path, 0)
    _edit_manifest(d, lambda m: m["params"].__setitem__("run_dir", str(d)))
    (d / "chunks" / "chunk_000001.npz").unlink()
    assert rf.main(["--resume", str(d), "--workers", "1", "--expect-fingerprint", "f" * 16]) == 2
    assert not (d / "chunks" / "chunk_000001.npz").exists()
    assert rf.main(["--resume", str(d), "--workers", "1", "--expect-fingerprint", dig]) == 0
    assert (d / "chunks" / "chunk_000001.npz").exists()
    single = tmp_path / "single"
    shutil.copytree(route1_runs / "single", single)
    (single / "_COMPLETE").unlink()
    assert rf.main(["--resume", str(single), "--workers", "1", "--expect-fingerprint", dig]) == 2   # not a shard
                                                                                                     # directory


def test_preflight_route2_y(tmp_path, capsys):
    base = ["--route", "2", "--state", "Y", "--rounds", "2", "--shots", "900", "--chunk", "300", "--seed", "5",
            "--allow-seed-overlap", "--out-root", str(tmp_path / "out"), "--run-id", "y"]
    fs = []
    for k in range(3):
        f = tmp_path / f"y{k}.json"
        assert rf.main(base + ["--shard", f"{k}/3", "--workers", "1", "--preflight", "--preflight-out", str(f)]) == 0
        fs.append(f)
    assert not (tmp_path / "out").exists()
    capsys.readouterr()
    assert rf.main(["--preflight-compare", *map(str, fs)]) == 0
    dig = _digest_from_output(capsys.readouterr().out)
    assert rf.main(base + ["--shard", "1/3", "--workers", "1", "--expect-fingerprint", dig]) == 0
    m = json.loads((tmp_path / "out" / "y_shard1of3" / "manifest.json").read_text(encoding="utf-8"))
    assert rf.identity_digest(rf.shard_identity(m)) == dig


def test_preflight_route2_t(tmp_path, magna_ok):
    base = ["--route", "2", "--check", "single", "--l", "2", "--rounds", "2", "--shots", "400", "--chunk", "100",
            "--seed", "7", "--allow-seed-overlap", "--out-root", str(tmp_path / "out"), "--run-id", "t", "--shard", "2/3",
            "--workers", "1"]
    f = tmp_path / "t2.json"
    assert rf.main(base + ["--preflight", "--preflight-out", str(f)]) == 0 and not (tmp_path / "out").exists()
    fp = json.loads(f.read_text(encoding="utf-8"))
    assert set(fp["identity"]["env"]) == set(rf.ENV_CHECK_KEYS_ROUTE2) and "magna" in fp["identity"]
    assert rf.main(base + ["--expect-fingerprint", fp["digest"]]) == 0
    m = json.loads((tmp_path / "out" / "t_shard2of3" / "manifest.json").read_text(encoding="utf-8"))
    assert rf.identity_digest(rf.shard_identity(m)) == fp["digest"]
