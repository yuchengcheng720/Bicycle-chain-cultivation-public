# -*- coding: utf-8 -*-
"""ldpc-level corpus gate: the currently installed ldpc (the vendored patched 2.4.1+bc.osdcs1) must
produce BP-OSD output **bitwise identical** to the PyPI-original ldpc 2.4.1 on a fixed corpus.

The expected values come from the PyPI-original wheel and then frozen
(`fixtures/ldpc_osd_corpus_expected.npz`); this test does not need the original. Inputs live in
`fixtures/ldpc_osd_corpus_inputs.npz` (real sector sub-problems at p=1e-3 from two switching circuits, labelled v1 and v2 in the fixture:
75 and 297 sector detectors, 930 and 4164 sector columns;
classes same / forced / augmented, plus the quant and unif flat-value variants, rand random
syndromes, samp sampled syndromes); the fuzz part (3000 random small matrices x 12 decodes) and the
edge cases are generated deterministically by `ldpc_osd_corpus.py`, with the input digest checked
first (so an RNG drift is not mistaken for a decoding difference).

Comparison convention (per call): converge, the decode output, osd0_decoding, osdw_decoding,
log_prob_ratios.
- Small-corpus layer: the first N_FULL calls per group compared as bitwise records (converge +
  packbits of the three solutions);
- Large-corpus layer: an 8-byte digest per call (including the float64 bytes of log_prob_ratios)
  compared individually, plus the whole-group sha256.
Coverage assertions guard against vacuous passes: the fraction entering OSD, the fraction with
osdw != osd0, the fraction of syndrome-inconsistent outputs, and the per-class OSD counts each have
hard-coded floors.

The fixture is a bitwise-equivalence gate; it must not be regenerated to accommodate new code.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.metadata as im
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ldpc_osd_corpus as C  # noqa: E402

INPUTS = HERE / "fixtures" / "ldpc_osd_corpus_inputs.npz"
EXPECTED = HERE / "fixtures" / "ldpc_osd_corpus_expected.npz"
PATCHED_VERSION = "2.4.1+bc.osdcs1"
FUZZ_SEED, FUZZ_CASES = 20261016, 3000

# The reference values pin the Linux ldpc build. On Windows the CPU stack installs the PyPI MSVC
# build of ldpc 2.4.1, which is not the vendored patch and is not bitwise identical to the Linux
# build, so the environment check and the bitwise corpus comparisons are expected to fail there
# (tests/platform_acceptance.py is the Windows decoder gate). samp-v1 happens to agree bitwise on
# Windows and is not marked.
WINDOWS_PYPI_LDPC = pytest.mark.xfail(
    sys.platform == "win32",
    reason="Windows uses the PyPI MSVC ldpc build; the reference values pin the Linux build",
    strict=False)

# Coverage floors (hard-coded): (minimum calls, floor on the OSD fraction, floor on the
# osdw != osd0 fraction of OSD calls, floor on the syndrome-inconsistent fraction)
FLOORS = {
    "v1_real": (10000, 0.55, 0.30, 0.0),
    "v1_quant": (3000, 0.40, 0.30, 0.0),
    "v1_unif": (3000, 0.40, 0.30, 0.0),
    "v1_rand": (1500, 0.90, 0.30, 0.80),
    "v1_samp": (3000, 0.10, 0.30, 0.0),
    "v2_real": (22000, 0.70, 0.30, 0.0),
    "v2_quant": (3000, 0.50, 0.30, 0.0),
    "v2_unif": (3000, 0.60, 0.30, 0.0),
    "v2_rand": (500, 0.95, 0.30, 0.85),
    "v2_samp": (3000, 0.40, 0.30, 0.0),
    "fuzz": (36000, 0.60, 0.50, 0.08),
    "edge": (200, 0.50, 0.20, 0.05),
}
MIN_OSD_REAL = {"v1": 5000, "v2": 15000}                       # floor on OSD entries of the real groups (v2 >= 15k)
MIN_OSD_PER_CLASS = {"v1": 150, "v2": 600}                     # floor on OSD entries per sub-problem class (same/forced/aug)


@functools.lru_cache(maxsize=1)
def _inputs():
    if not INPUTS.exists():
        pytest.skip(f"corpus fixture absent: {INPUTS}")
    return np.load(INPUTS)


@functools.lru_cache(maxsize=1)
def _expected():
    if not EXPECTED.exists():
        pytest.skip(f"expected-values fixture absent: {EXPECTED}")
    z = np.load(EXPECTED)
    return z, json.loads(str(z["meta_json"]))


@functools.lru_cache(maxsize=2)
def _line(line):
    return C.line_matrices(_inputs(), line)


def _compare(name: str, rec: C.Recorder):
    z, meta = _expected()
    n_exp = int(z[f"{name}__n"])
    assert len(rec.digests) == n_exp, f"{name}: call count {len(rec.digests)} != expected {n_exp}"
    # small-corpus layer: bitwise records
    lens = z[f"{name}__full_len"]
    full = z[f"{name}__full"].tobytes()
    assert len(rec.full) == len(lens)
    off = 0
    for j, (L, r) in enumerate(zip(lens, rec.full)):
        e = full[off:off + int(L)]
        off += int(L)
        assert r == e, f"{name}: call {j} bitwise record differs (converge/out/osd0/osdw)"
    # large-corpus layer: per-call digests + whole-group sha256
    got = np.frombuffer(b"".join(rec.digests), np.uint8).reshape(-1, 8)
    bad = np.flatnonzero((got != z[f"{name}__digest"]).any(axis=1))
    assert len(bad) == 0, f"{name}: {len(bad)}/{n_exp} call digests differ, first few {bad[:10].tolist()}"
    assert rec.h.digest() == z[f"{name}__sha256"].tobytes(), f"{name}: whole-group sha256 differs"
    # flags (already implied by the digests; checked once more explicitly)
    for f, live in (("conv", rec.conv), ("diff", rec.diff), ("sat", rec.sat)):
        assert np.array_equal(np.packbits(np.array(live, bool)), z[f"{name}__{f}"]), f"{name}: flag {f} differs"


def _coverage(name: str, rec: C.Recorder):
    n_min, f_osd, f_diff, f_unsat = FLOORS[name]
    st = rec.stats()
    assert st["n"] >= n_min, f"{name}: call count {st['n']} < {n_min}"
    assert st["frac_osd"] >= f_osd, f"{name}: OSD fraction {st['frac_osd']:.3f} < {f_osd}"
    assert st["frac_diff_of_osd"] >= f_diff, f"{name}: osdw != osd0 fraction {st['frac_diff_of_osd']:.3f} < {f_diff}"
    assert st["frac_unsat"] >= f_unsat, f"{name}: syndrome-inconsistent fraction {st['frac_unsat']:.3f} < {f_unsat}"
    return st


@WINDOWS_PYPI_LDPC
def test_installed_ldpc_is_vendored_patch():
    """Environment check: the installed ldpc is the vendored patched build (this gate also passes
    bitwise against the PyPI original; the performance claims hold for the patched build only)."""
    assert im.version("ldpc") == PATCHED_VERSION, f"ldpc version {im.version('ldpc')}, expected vendored {PATCHED_VERSION}"


def test_fixture_meta_is_pypi_original():
    _, meta = _expected()
    assert meta["ldpc_version"] == C.PYPI_LDPC_VERSION
    assert meta["bposd_so_sha256"] == C.PYPI_BPOSD_SO_SHA256
    assert meta["inputs_sha256"] == hashlib.sha256(INPUTS.read_bytes()).hexdigest(), "inputs fixture does not match the expected values"
    assert meta["N_FULL"] == C.N_FULL


@pytest.mark.parametrize("var,line", [
    pytest.param(var, line, marks=() if (var, line) == ("samp", "v1") else WINDOWS_PYPI_LDPC)
    for var in ("real", "quant", "unif", "rand", "samp") for line in ("v1", "v2")])
def test_line_corpus_bitwise(line, var):
    from ldpc.bposd_decoder import BpOsdDecoder
    z = _inputs()
    _, meta = _expected()
    assert C.line_input_digest(z, line) == meta["input_digest"][line]
    mats, chans = _line(line)
    name, calls, tf = [g for g in C.line_groups(z, line) if g[0] == f"{line}_{var}"][0]
    rec = C.run_line_group(mats, chans, calls, tf, BpOsdDecoder)
    _coverage(name, rec)
    if var == "real":
        conv = np.array(rec.conv, bool)
        assert int((~conv).sum()) >= MIN_OSD_REAL[line], f"{name}: OSD entries {(~conv).sum()} < {MIN_OSD_REAL[line]}"
        cls = z[f"{line}__real_class"]
        for c, cname in enumerate(C.CLASS_NAMES):
            k = int(((cls == c) & ~conv).sum())
            assert k >= MIN_OSD_PER_CLASS[line], f"{name}: class {cname} entered OSD {k} times < {MIN_OSD_PER_CLASS[line]}"
    _compare(name, rec)


@WINDOWS_PYPI_LDPC
def test_fuzz_bitwise():
    from ldpc.bposd_decoder import BpOsdDecoder
    _, meta = _expected()
    jobs = C.fuzz_jobs(FUZZ_SEED, FUZZ_CASES)
    assert len(jobs) >= 3000
    assert C.jobs_input_digest(jobs) == meta["input_digest"]["fuzz"], "fuzz input drift (numpy RNG?), not a decoding difference"
    rec, _ = C.run_jobs(jobs, BpOsdDecoder)
    _coverage("fuzz", rec)
    # OSD_E is covered too (behaviour must be unchanged), and compatible OSD_CS calls that improved
    # on OSD-0 are plentiful
    meth = np.repeat([j[2]["osd_method"] for j in jobs], [len(j[3]) for j in jobs])
    conv, diff, sat = (np.array(x, bool) for x in (rec.conv, rec.diff, rec.sat))
    assert int(((meth == "OSD_E") & ~conv).sum()) >= 3000
    assert int(((meth == "OSD_CS") & ~conv & sat & diff).sum()) >= 10000      # B path with candidates improving on OSD-0
    assert int(((meth == "OSD_CS") & ~conv & ~sat).sum()) >= 3000              # C path (inconsistent)
    _compare("fuzz", rec)


@WINDOWS_PYPI_LDPC
def test_edge_cases_bitwise():
    from ldpc.bposd_decoder import BpOsdDecoder
    z, meta = _expected()
    jobs = C.edge_jobs()
    assert C.jobs_input_digest(jobs) == meta["input_digest"]["edge"], "edge-case input drift, not a decoding difference"
    rec, tags = C.run_jobs(jobs, BpOsdDecoder)
    assert tags == [str(t) for t in z["edge__tags"]]
    _coverage("edge", rec)
    conv = np.array(rec.conv, bool)
    tags = np.array(tags)
    for t in sorted(set(tags)):
        assert int((~conv[tags == t]).sum()) >= 1, f"edge case {t} never entered OSD"
    _compare("edge", rec)
