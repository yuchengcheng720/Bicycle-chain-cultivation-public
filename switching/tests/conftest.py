# -*- coding: utf-8 -*-
"""Shared test configuration: put the module root (switching/) on sys.path; decoder package dir for read-only imports."""
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
DECODER_DIR = MODULE_ROOT.parent / "decoder_soft_output_filter"
sys.path.insert(0, str(MODULE_ROOT))
sys.dont_write_bytecode = True   # tests import the decoder package read-only: no __pycache__ written into it
