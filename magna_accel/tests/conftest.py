"""Shared test setup for magna_accel: module directory on sys.path; the slow marker (skipped by default, enabled
by --run-slow or MAGNA_ACCEL_SLOW=1).

Run from the repository root (single process, small samples):

    python -m pytest magna_accel/tests -q [--run-slow]

The tests do not read or write any results/; temporary .magna files go only to pytest's tmp_path.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

MOD = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures"
if str(MOD) not in sys.path:
    sys.path.insert(0, str(MOD))


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run the slow-marked full gates (zflag, 4.65e6 pair equivalence)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: full gates, >30 s per item; skipped by default")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow") or os.environ.get("MAGNA_ACCEL_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: pass --run-slow or set MAGNA_ACCEL_SLOW=1")
    for it in items:
        if "slow" in it.keywords:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def mf():
    """With MAGNA_ACCEL_VARIANT=<output dir of build_native.sh> test the locally built variant; otherwise the
    installed magna (vendored wheel)."""
    import magna_fast
    var = os.environ.get("MAGNA_ACCEL_VARIANT")
    if var and magna_fast._variant is None:
        magna_fast.use_variant(var)
    return magna_fast


@pytest.fixture(scope="session")
def fc_double(mf):
    return mf.FastCircuit(str(FIX / "enum_double_uniform_T.magna"), nobs=1)


@pytest.fixture(scope="session")
def fk_double(mf, fc_double):
    return mf.FrameKeys(fc_double)
