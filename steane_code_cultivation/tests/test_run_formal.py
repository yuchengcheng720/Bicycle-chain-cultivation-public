# -*- coding: utf-8 -*-
"""Gate: the formal-batch entry point run_formal.py (everything is written under tmp dirs, results/ untouched; single process).

Smoke test (defaults = formal configuration, directory layout and manifest contents), chunked determinism (summary = the sum of
independent recomputations of the chunks with derived seeds; thread count does not affect the result), resume skips completed
chunks, rejection on parameter / code / environment / circuit mismatch (exit code 2), rejection when run_id already exists,
--summarize marking partial, and an error when the clifft version cannot be determined.
"""
import hashlib
import json

import clifft
import pytest

import clifft_simulator as simulate
import run_formal as rf

SHOTS, CHUNK, SEED = 2500, 1000, 7
# Statistics fields (fidelity_stats.summarize plus run metadata): summary.json must be a superset of them
STATS_KEYS = {"run_id", "style", "mode", "p", "shots", "discards", "passed", "keep_rate_raw", "attempts_raw",
                  "attempts_laplace", "logical_errors", "kept_err", "kept_err_wilson95_lo", "kept_err_wilson95_hi",
                  "observable_ones", "seconds", "seed", "batch_policy", "noise", "check"}


def _run(tmp_path, *extra, run_id="r"):
    return rf.main(["--shots", str(SHOTS), "--seed", str(SEED), "--chunk", str(CHUNK), "--threads", "1",
                    "--out-root", str(tmp_path), "--run-id", run_id, *extra])


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_smoke_defaults_and_files(tmp_path):
    assert _run(tmp_path) == 0
    d = tmp_path / "r"
    for name in ("manifest.json", "summary.json", "_COMPLETE", "run.log", "timing.jsonl",
                 "cult_noiseless.stim", "cult_noisy.stim", "cult_input.clifft.txt"):
        assert (d / name).exists(), name
    assert sorted(f.name for f in (d / "chunks").iterdir()) == [f"chunk_{i:06d}.json" for i in range(3)]
    assert len((d / "timing.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    man, s = _json(d / "manifest.json"), _json(d / "summary.json")
    P = man["params"]
    assert {k: P[k] for k in ("style", "mode", "p", "noise", "check", "schedule")} == \
        {"style": "unitary", "mode": "T", "p": 1e-3, "noise": "uniform", "check": "zflag", "schedule": "compact"}
    for name, sha in man["circuits"].items():                       # manifest circuit sha = on-disk file bytes
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == sha
    assert man["circuit_info"]["body_steps"] == 41 and man["circuit_info"]["num_detectors"] == 22
    assert man["noise_writing"].startswith("rules-1-6-direct")                 # compact: rules 1-6 direct noise writing
    assert man["circuit_info"]["noise_audit"]["ok"] and not any(man["circuit_info"]["noise_audit"]["counts"].values())
    assert "noise_audit.py" in man["code_sha256"]
    code = man["code_sha256"]
    assert {"run_formal.py", "injection_circuit.py", "circuit_schedule.py", "check_variants.py",
            "_vendor/PROVENANCE.md", "_vendor/cultiv/_construction/_cultivation_stage.py",
            "_vendor/gen/_chunk/_noise.py"} <= set(code)
    assert man["env"]["clifft"] == clifft.__version__ and man["env"]["cpu"]
    assert STATS_KEYS | {"schedule"} <= set(s)
    assert s["shots"] == SHOTS and not s["partial"] and s["n_chunks_done"] == 3
    assert 0.6 < s["keep_rate_raw"] < 0.75 and s["timing"]["cpu_s_per_shot"] > 0


def test_summary_equals_independent_chunks_and_threads_invariant(tmp_path):
    assert _run(tmp_path, run_id="a") == 0
    assert rf.main(["--shots", str(SHOTS), "--seed", str(SEED), "--chunk", str(CHUNK), "--threads", "2",
                    "--out-root", str(tmp_path), "--run-id", "b"]) == 0
    sa, sb = _json(tmp_path / "a" / "summary.json"), _json(tmp_path / "b" / "summary.json")
    for k in ("shots", "passed", "logical_errors", "observable_ones"):
        assert sa[k] == sb[k]
    # independent recomputation: chunk i = sample_survivors(same program, n_i, chunk_seed(seed, i))
    texts = rf.build_texts(_json(tmp_path / "a" / "manifest.json")["params"])
    prog = rf.compile_program(texts)
    passed = errors = 0
    for i in range(3):
        n = min(CHUNK, SHOTS - i * CHUNK)
        r = simulate.run_survivors(prog, shots=n, seed=rf.chunk_seed(SEED, i))
        passed, errors = passed + r.passed_shots, errors + r.logical_errors
    assert (passed, errors) == (sa["passed"], sa["logical_errors"])


def test_chunk_seed_derivation():
    seeds = {rf.chunk_seed(s, i) for s in (7, 8) for i in range(4)}
    assert len(seeds) == 8                                          # batches with adjacent seeds share no chunk seeds
    assert rf.chunk_seed(7, 1) == rf.chunk_seed(7, 1) and 0 <= rf.chunk_seed(7, 1) < 2 ** 64


def test_resume_skips_completed_chunks(tmp_path):
    assert _run(tmp_path) == 0
    d = tmp_path / "r"
    keep = {i: (d / "chunks" / f"chunk_{i:06d}.json").read_bytes() for i in (0, 2)}
    lost = _json(d / "chunks" / "chunk_000001.json")
    (d / "chunks" / "chunk_000001.json").unlink()                   # simulate an interruption: chunk 1 missing, _COMPLETE not written
    (d / "_COMPLETE").unlink()
    assert rf.main(["--summarize", str(d)]) == 0
    assert _json(d / "summary.json")["partial"] is True
    assert rf.main(["--resume", str(d)]) == 0
    assert (d / "_COMPLETE").exists()
    for i, b in keep.items():                                       # completed chunks are not rerun
        assert (d / "chunks" / f"chunk_{i:06d}.json").read_bytes() == b
    redo = _json(d / "chunks" / "chunk_000001.json")
    assert {k: redo[k] for k in ("seed", "shots", "passed", "logical_errors")} == \
        {k: lost[k] for k in ("seed", "shots", "passed", "logical_errors")}
    assert len((d / "timing.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    before = (d / "summary.json").read_bytes()
    assert rf.main(["--resume", str(d)]) == 0                       # already _COMPLETE: do nothing
    assert (d / "summary.json").read_bytes() == before


def _break(tmp_path, mutate):
    assert _run(tmp_path) == 0
    d = tmp_path / "r"
    (d / "chunks" / "chunk_000002.json").unlink()
    (d / "_COMPLETE").unlink()
    if mutate is not None:
        man = _json(d / "manifest.json")
        mutate(man)
        (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


@pytest.mark.parametrize("extra", [["--seed", "8"], ["--check", "double"], ["--schedule", "gen"],
                                   ["--shots", "3000"], ["--p", "0.002"]])
def test_resume_rejects_param_mismatch(tmp_path, extra):
    d = _break(tmp_path, None)
    assert rf.main(["--resume", str(d), *extra]) == 2
    assert not (d / "chunks" / "chunk_000002.json").exists()


@pytest.mark.parametrize("what", ["code", "env", "circuit"])
def test_resume_rejects_code_env_circuit_mismatch(tmp_path, what):
    def mutate(man):
        if what == "code":
            man["code_sha256"]["_vendor/gen/_chunk/_noise.py"] = "0" * 64
        elif what == "env":
            man["env"]["clifft"] = "0.0.0"
        else:
            man["circuits"]["cult_input.clifft.txt"] = "0" * 64
    d = _break(tmp_path, mutate)
    assert rf.main(["--resume", str(d)]) == 2
    assert not (d / "_COMPLETE").exists()


def test_run_id_exists_rejected(tmp_path):
    assert _run(tmp_path) == 0
    assert _run(tmp_path) == 2
    (tmp_path / "x").mkdir()
    assert _run(tmp_path, run_id="x") == 2
    assert not any((tmp_path / "x").iterdir())


def test_default_run_id():
    P = dict(style="unitary", mode="T", noise="uniform", check="zflag", schedule="compact", shots=10, seed=3)
    assert rf.default_run_id(P) == "unitary-T-zflag-compact-shots10-formal-seed3"
    assert rf.default_run_id({**P, "check": "double", "schedule": "gen"}) == \
        "unitary-T-double-gen-shots10-formal-seed3"


def test_clifft_version_unavailable_raises(monkeypatch):
    import importlib.metadata as md

    def nope(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "version", nope)
    monkeypatch.delattr(clifft, "__version__", raising=False)
    with pytest.raises(RuntimeError):
        rf.clifft_version()

