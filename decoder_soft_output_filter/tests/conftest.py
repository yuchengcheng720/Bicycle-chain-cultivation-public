# -*- coding: utf-8 -*-
"""Shared test configuration: module paths and the session-wide circuit / decoder fixtures.

The switch circuit comes from the sibling switching module (routes.route1, the BC(3,7) single-switch
line whose DEM also generated the relay_bp_bc corpus fixtures); the decoder uses the default fast
Relay backend. Building the p=1e-3, R=3 decoder takes about 1-2 s, so it is shared per session.
"""
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
SWITCHING = MODULE_ROOT.parent / "switching"
for _p in (str(MODULE_ROOT), str(SWITCHING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@pytest.fixture(scope="session")
def switch():
    from routes.route1 import build_route1
    return build_route1(p=1e-3, version="stim")


@pytest.fixture(scope="session")
def decoder(switch):
    from soft_output_decoder import SoftOutputDecoder
    return SoftOutputDecoder(switch, seed=7)
