# -*- coding: utf-8 -*-
"""The single build recipe of the decode native extensions.

The recipe is ``ce.load(name, sources=[kernel.cu, bind.cpp], build_directory=..., extra_cuda_cflags=["-O3", *extra, <gencode>])``
(torch.utils.cpp_extension), fixed in three respects:

1. Source directories = the in-package ``kernels/relay_sched`` and ``kernels/ge_micro`` (the trimmed
   production sources; interface: ./docs/KERNEL_INTERFACE.md); extension names ``relay_sched_native``, ``ge_micro_native``.
2. arch = the constant ``config.driver.KERNEL_ARCH``, written into the nvcc flags as
   ``-gencode=arch=compute_XY,code=sm_XY`` directly. torch ``_get_cuda_arch_flags`` returns an empty
   list when it sees a user flag containing ``arch`` and never reads ``TORCH_CUDA_ARCH_LIST``, so that env
   changes nothing; the generated gencode equals the one torch auto-generates for TORCH_CUDA_ARCH_LIST=8.0 (no +PTX:
   sm_80 SASS only, which runs on compute capability 8.x devices).
3. Build directory = package-private ``<pkg root>/<KERNEL_BUILD_RELDIR>/<extension>``, so no other build directory of
   the same extension name is reused (an identical name and directory would be mistaken by ninja for a cache hit).

Caller: the bootstrap section of ``seam/decode_seam.py`` (it
injects ``osd_gpu._GE_NATIVE_MOD`` / ``relay_native._MOD``); the release build happens on
first decode-stack import (no separate deploy tool ships with the package). Toolchain env (CUDA_HOME, CXX, MAX_JOBS, ...) only selects the compiler; nothing is read in this module.
"""
from __future__ import annotations

from pathlib import Path

from route2production_gpu.config import defaults as D
from route2production_gpu.config.driver import pkg_path


def arch_gencode(arch: str = D.KERNEL_ARCH) -> str:
    """"8.0" -> "-gencode=arch=compute_80,code=sm_80" (the same flag torch generates for "8.0")."""
    major, minor = (int(x) for x in str(arch).split("."))
    num = f"{major}{minor}"
    return f"-gencode=arch=compute_{num},code=sm_{num}"


def build_dir(ext: str) -> Path:
    if ext not in D.KERNEL_SPECS:
        raise KeyError(f"unknown extension {ext!r}; known: {sorted(D.KERNEL_SPECS)}")
    return pkg_path(D.KERNEL_BUILD_RELDIR) / ext


def recipe(ext: str) -> dict:
    """All keyword arguments of ``ce.load`` (pure data, no torch import; used by tests and deployment listings)."""
    src_rel, extra = D.KERNEL_SPECS[ext]
    src = pkg_path(src_rel)
    return {"name": ext,
            "sources": [str(src / "kernel.cu"), str(src / "bind.cpp")],
            "build_directory": str(build_dir(ext)),
            "extra_cuda_cflags": ["-O3", *extra, arch_gencode()]}


def load_extension(ext: str, *, verbose: bool = False):
    """Compile (ninja incremental) and load one decode native extension; returns the pybind module. Failures raise as-is."""
    import torch  # noqa: F401,PLC0415  as in the source: trigger torch/cuda init before ce.load
    from torch.utils import cpp_extension as ce  # noqa: PLC0415

    kw = recipe(ext)
    for s in kw["sources"]:
        if not Path(s).is_file():
            raise FileNotFoundError(f"{ext} source file missing: {s}")
    Path(kw["build_directory"]).mkdir(parents=True, exist_ok=True)
    return ce.load(verbose=verbose, **kw)
