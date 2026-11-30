# -*- coding: utf-8 -*-
"""Gate check on the noise cropping of cl_enum.noise_window: with the full window and no excluded qubits
the cropped circuit's DEM is textually identical to the original circuit's DEM; with an empty window the
DEM contains no error mechanisms at all."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[2]                          # the repository root
sys.path.insert(0, str(ROOT))

from cl_enum import noise_window  # noqa: E402
from switching.routes.route1 import build_route1  # noqa: E402
from switching.routes.route2 import build_route2  # noqa: E402

for name, c in [("route1 l=3", build_route1(p=1e-3, p_init=0.0, l=3).circuit),
                ("route2 catm3z stim_ref r2", build_route2(p=1e-3, p_init=0.0, l=5, rounds13=2, version="stim_ref").circuit)]:
    full, _ = noise_window(c, 0, 10**9, set())
    same = str(full.detector_error_model(decompose_errors=False)) == str(c.detector_error_model(decompose_errors=False))
    empty, _ = noise_window(c, -1, -1, set())
    ne = empty.detector_error_model(decompose_errors=False).num_errors
    print(name, "full-window DEM identical:", same, "| empty-window num_errors:", ne)
    assert same and ne == 0
print("GATE PASS")
