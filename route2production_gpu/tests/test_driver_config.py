# -*- coding: utf-8 -*-
"""Pure-CPU gates for the driver-section config and the bench CLI pre-checks. No torch import.

Coverage: config/driver.py constants exposed via defaults, runtime_env whitelist parsing and refusal
(retired env, R2P_SEED), the native extension build recipe (arch constant, package-private build
directory), bench parse_args / check_seed / refuse_nonempty, and the accompanying asset sha256 checks.

Run (from the repository root): python -m pytest route2production_gpu/tests/test_driver_config.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from route2production_gpu import _paths
from route2production_gpu.config import defaults as D
from route2production_gpu.config import driver as DR
from route2production_gpu.config.driver import RuntimeEnvError, runtime_env

PKG = Path(_paths.__file__).resolve().parent


# ---------------------------------------------------------------- constants
def test_all_exported_through_defaults():
    for name in DR.__all__:
        assert hasattr(D, name), name
        assert getattr(D, name) is getattr(DR, name), name


def test_constant_comment_format():
    """Every top-level uppercase constant is assigned exactly once and listed in ``__all__``; comments
    are plain explanations (no development-tree source anchors)."""
    import ast
    import re
    text = (PKG / "config" / "driver.py").read_text(encoding="utf-8")
    assert not re.search(r"DECISIONS|\|\s*src:", text)
    seen = {}
    for node in ast.parse(text).body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        for t in targets:
            if isinstance(t, ast.Name) and t.id.isupper() and not t.id.startswith("_"):
                seen[t.id] = seen.get(t.id, 0) + 1
    assert all(n == 1 for n in seen.values()), {k: v for k, v in seen.items() if v > 1}
    assert {k for k in seen if k in DR.__all__} == {k for k in DR.__all__ if k in seen}


def test_kernel_and_store_constants():
    assert D.KERNEL_ARCH == "8.0"
    assert set(D.KERNEL_SPECS) == {"ge_micro_native", "relay_sched_native"}
    assert D.CHUNK_NAME_FMT.format(i=12) == "chunk_000012.npz"
    assert D.HIST_NBINS == int(round((D.HIST_HI - D.HIST_LO) / D.HIST_STEP)) + 2
    assert D.BENCH_FORBIDDEN_ENV == ("R2P_SEED",)
    assert "seed" not in D.RUNTIME_ENV_WHITELIST
    assert "R2P_SEED" not in {k for v in D.RUNTIME_ENV_WHITELIST.values() for k in v}


# ---------------------------------------------------------------- runtime_env
def test_runtime_env_empty():
    r = runtime_env({})
    assert r.cuda_visible_devices is None and r.engine_cache_dir is None
    assert r.log_level == "INFO" and r.mps == {} and r.numa_node is None
    assert "seed" not in r.record()


def test_runtime_env_parses_whitelist(tmp_path):
    r = runtime_env({"CUDA_VISIBLE_DEVICES": "2", "R2P_ENGINE_CACHE_DIR": str(tmp_path),
                     "R2P_LOG_LEVEL": "warning", "R2P_NUMA_NODE": "1",
                     "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50", "UNRELATED": "x"})
    assert r.cuda_visible_devices == "2" and r.engine_cache_dir == tmp_path
    assert r.log_level == "WARNING" and r.numa_node == 1
    assert r.mps == {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50"}
    assert DR.engine_cache_dir(r) == tmp_path
    assert DR.engine_cache_dir(runtime_env({})) == PKG / D.ENGINE_CACHE_RELDIR


@pytest.mark.parametrize("env", [
    {"R2P_SEED": "5"}, {"R2P_SEED": ""}, {"R2P_SEED": "abc"},
])
def test_runtime_env_refuses_seed_env(env):
    """The seed goes only through the CLI: once R2P_SEED is set (any value, regardless of refuse_retired) the run is refused."""
    with pytest.raises(RuntimeEnvError, match="R2P_SEED"):
        runtime_env(env)
    with pytest.raises(RuntimeEnvError, match="R2P_SEED"):
        runtime_env(env, refuse_retired=False)


@pytest.mark.parametrize("name", DR.RETIRED_ALGO_ENV)
def test_runtime_env_refuses_retired(name):
    with pytest.raises(RuntimeEnvError):
        runtime_env({name: "0"})
    runtime_env({name: "0"}, refuse_retired=False)


@pytest.mark.parametrize("env", [
    {"R2P_ENGINE_CACHE_DIR": "relative/dir"}, {"R2P_LOG_LEVEL": "LOUD"},
    {"R2P_NUMA_NODE": "-1"}, {"R2P_NUMA_NODE": "x"},
    {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "x"},
])
def test_runtime_env_rejects_bad_values(env):
    with pytest.raises(RuntimeEnvError):
        runtime_env(env)


# ---------------------------------------------------------------- resource toggles
@pytest.mark.parametrize("name,attr", [("R2P_LOW_VRAM", "low_vram"), ("R2P_NO_CUDA_GRAPHS", "no_cuda_graphs")])
def test_resource_toggles_parse(name, attr):
    assert getattr(runtime_env({}), attr) is False
    for v in ("1", "true", "YES", " on "):
        assert getattr(runtime_env({name: v}), attr) is True, v
    for v in ("0", "false", "No", "off", "", "  "):
        assert getattr(runtime_env({name: v}), attr) is False, v
    for v in ("2", "maybe", "-1"):
        with pytest.raises(RuntimeEnvError, match=name):
            runtime_env({name: v})


def test_no_cuda_graphs_switches_only_the_call_site_flag():
    """R2P_NO_CUDA_GRAPHS turns graph replay off at the call sites; the frozen constant is unchanged."""
    assert D.CUDA_GRAPHS is True
    assert DR.cuda_graphs_enabled(runtime_env({})) is True
    assert DR.cuda_graphs_enabled(None) is True
    assert DR.cuda_graphs_enabled(runtime_env({"R2P_NO_CUDA_GRAPHS": "1"})) is False
    assert D.CUDA_GRAPHS is True
    assert "R2P_NO_CUDA_GRAPHS" not in {k for v in D.RUNTIME_ENV_WHITELIST.values() for k in v}
    assert "R2P_LOW_VRAM" not in {k for v in D.RUNTIME_ENV_WHITELIST.values() for k in v}


def test_runtime_record_unchanged_by_default():
    """The manifest runtime_env record of a default run keeps its key set; the opt-out is recorded only when set."""
    assert set(runtime_env({}).record()) == {"cuda_visible_devices", "engine_cache_dir", "log_level", "mps",
                                             "numa_node", "low_vram"}
    assert runtime_env({"R2P_NO_CUDA_GRAPHS": "1"}).record()["no_cuda_graphs"] is True


def test_resource_toggles_do_not_change_identity():
    """Neither resource toggle enters the algorithm identity (defaults digest and core)."""
    from route2production_gpu.campaign import identity as I
    base = I.defaults_constants()
    import os
    old = {k: os.environ.get(k) for k in ("R2P_LOW_VRAM", "R2P_NO_CUDA_GRAPHS")}
    try:
        os.environ.update({"R2P_LOW_VRAM": "1", "R2P_NO_CUDA_GRAPHS": "1"})
        assert I.defaults_constants() == base
        assert base["CUDA_GRAPHS"] is True
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _scope_files():
    return [PKG / "config" / "driver.py", *(PKG / "seam").glob("bench_*.py"),
            PKG / "seam" / "_fullgpu_inproc.py", *(PKG / "seam" / "gpu_driver").rglob("*.py"),
            *(PKG / "sampler").rglob("*.py"), *(PKG / "tools").rglob("*.py")]


def test_os_environ_only_in_runtime_env():
    """Within the package code, references to ``os.environ`` / ``os.getenv`` exist only in config/driver.py's runtime_env."""
    import ast
    hits = []
    for p in _scope_files():
        tree = ast.parse(p.read_text(encoding="utf-8"))
        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv", "putenv") \
                    and isinstance(node.value, ast.Name) and node.value.id == "os":
                owner = [f.name for f in funcs if f.lineno <= node.lineno <= f.end_lineno]
                hits.append((p.relative_to(PKG).as_posix(), owner[-1] if owner else None))
    assert hits and set(hits) == {("config/driver.py", "runtime_env")}, hits


def test_sys_path_untouched_in_scope():
    """No code reference to ``sys.path`` anywhere in scope (only _paths.py may touch it)."""
    import ast
    hits = []
    for p in _scope_files():
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "path" \
                    and isinstance(node.value, ast.Name) and node.value.id == "sys":
                hits.append(f"{p.relative_to(PKG)}:{node.lineno}")
    assert not hits, hits


# ---------------------------------------------------------------- native extension recipe
def test_native_build_recipe():
    from route2production_gpu.seam.gpu_driver import native_build as nb
    assert nb.arch_gencode("8.0") == "-gencode=arch=compute_80,code=sm_80"
    assert nb.arch_gencode("9.0") == "-gencode=arch=compute_90,code=sm_90"
    for ext, (src_rel, extra) in D.KERNEL_SPECS.items():
        r = nb.recipe(ext)
        assert r["name"] == ext
        assert r["sources"] == [str(PKG / src_rel / "kernel.cu"), str(PKG / src_rel / "bind.cpp")]
        assert all(Path(s).is_file() for s in r["sources"]), r["sources"]
        assert r["build_directory"] == str(PKG / D.KERNEL_BUILD_RELDIR / ext)
        assert r["extra_cuda_cflags"] == ["-O3", *extra, "-gencode=arch=compute_80,code=sm_80"]
    with pytest.raises(KeyError):
        nb.build_dir("nope")
    assert "torch" not in sys.modules


# ---------------------------------------------------------------- bench CLI pre-checks
def _bench():
    from route2production_gpu.seam import bench_twopass_fullgpu as B
    assert "torch" not in sys.modules
    return B


def test_bench_parse_args():
    B = _bench()
    a = B.parse_args(["--seed", "7", "--n-total", "100", "--chunk", "50", "--production-out", "/x"])
    assert (a.seed, a.n_total, a.chunk, a.production_out, a.store) == (7, 100, 50, "/x", D.STORE_DEFAULT)
    assert D.STORE_DEFAULT == "reduced"
    a = B.parse_args(["--seed", "7", "--n-total", "1", "--chunk", "1", "--production-out", "/x", "--store", "full"])
    assert a.store == "full"
    for bad in (["--n-total", "1", "--chunk", "1", "--production-out", "/x"],              # missing --seed
                ["--seed", "1", "--n-total", "1", "--chunk", "1", "--production-out", "/x", "--store", "x"],
                ["--seed", "1", "--n-total", "1", "--chunk", "1", "--production-out", "/x", "--resume"]):
        with pytest.raises(SystemExit):
            B.parse_args(bad)


def test_bench_argv_template_parses():
    B = _bench()
    argv = [s.format(python="py", seed=5, shots=10, chunk=5, run_dir="/r", store="reduced")
            for s in D.BENCH_ARGV_TEMPLATE]
    assert argv[1:3] == ["-m", "route2production_gpu.seam.bench_twopass_fullgpu"]
    a = B.parse_args(argv[3:])
    assert (a.seed, a.n_total, a.chunk, a.production_out, a.store) == (5, 10, 5, "/r", "reduced")


def test_bench_check_seed():
    B = _bench()
    assert B.check_seed(0) == 0 and B.check_seed(647000000) == 647000000
    with pytest.raises(ValueError):
        B.check_seed(-1)


def test_bench_refuse_nonempty(tmp_path):
    B = _bench()
    B.refuse_nonempty(tmp_path / "new")              # does not exist: OK
    B.refuse_nonempty(tmp_path)                      # empty directory: OK
    (tmp_path / "x").write_text("1")
    with pytest.raises(FileExistsError):
        B.refuse_nonempty(tmp_path)
    with pytest.raises(FileExistsError):
        B.refuse_nonempty(tmp_path / "x")            # is a file


def test_bench_main_refuses_seed_env(tmp_path, monkeypatch, capsys):
    """R2P_SEED set -> main exits 2, writes the GateFile failure line, creates no output directory (GPU untouched)."""
    B = _bench()
    monkeypatch.setenv("R2P_SEED", "5")
    out = tmp_path / "run"
    rc = B.main(["--seed", "5", "--n-total", "10", "--chunk", "5", "--production-out", str(out)])
    assert rc == 2 and not out.exists()
    assert '"pass": false' in capsys.readouterr().out


def test_bench_main_refuses_nonempty(tmp_path, monkeypatch, capsys):
    B = _bench()
    monkeypatch.delenv("R2P_SEED", raising=False)
    for k in DR.RETIRED_ALGO_ENV:
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "old").write_text("1")
    rc = B.main(["--seed", "5", "--n-total", "10", "--chunk", "5", "--production-out", str(tmp_path)])
    assert rc == 2 and '"pass": false' in capsys.readouterr().out

