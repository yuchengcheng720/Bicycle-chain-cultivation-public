# -*- coding: utf-8 -*-
"""Shared test configuration: put the module root on sys.path; locate the baseline fixture directory."""
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

# Baseline circuit fixtures (copied in from the upstream read-only reference; Windows CRLF line endings)
BASELINE_DIR = Path(__file__).resolve().parent / "baseline"

# Stem naming: bell has no suffix (upstream historical reasons); the others carry the style name
BASELINE_STEMS = {
    "bell": "gidney_d3_cult",
    "unitary": "gidney_d3_cult_unitary",
    "degenerate": "gidney_d3_cult_degenerate",
}
INJECT_STYLES = ("degenerate", "bell", "unitary")

# double + gen circuit parameters (as used by the tests/baseline/ fixtures): the module default is
# zflag + compact, so every test that pins double + gen bytes or values passes this set explicitly
LEGACY = {"check": "double", "schedule": "gen"}
