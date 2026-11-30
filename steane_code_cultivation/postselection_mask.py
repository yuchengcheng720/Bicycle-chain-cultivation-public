# -*- coding: utf-8 -*-
"""Postselection mask (full-detector convention).

Every detector in the cultivation circuit is a check — including the 3-coordinate MPP boundary
detectors appended by add_mpp_boundaries. Taking a partial mask by coordinate tag (5th coordinate
== -9) would miss them, producing a spurious "T/S=1.00" and inflating kept_err by four orders of
magnitude. Hence the only valid convention here is the all-ones mask (perfectionist semantics).

The mask must be precomputed on the stim side (clifft silently drops coordinate annotations and has
no coordinate query API); this module also provides a coordinate composition summary for the
manifest.
"""
import stim


def full_postselection_mask(circuit: stim.Circuit) -> list[int]:
    """All-ones mask counting in every detector (flat 0/1 per detector, clifft format)."""
    n = circuit.num_detectors
    if n == 0:
        raise ValueError("circuit has no detectors — not a cultivation circuit")
    return [1] * n


def detector_coordinate_summary(circuit: stim.Circuit) -> dict:
    """Summary of detector coordinate composition: total / (…,-1,-9) stage-tagged / 3-coordinate MPP
    boundary ones."""
    coords = circuit.get_detector_coordinates()
    n_total = circuit.num_detectors
    n_tagged = 0
    n_boundary = 0
    for d in range(n_total):
        c = coords.get(d, [])
        if len(c) >= 5 and c[4] == -9:
            n_tagged += 1
        elif len(c) <= 3:
            n_boundary += 1
    return {
        "num_detectors": n_total,
        "n_stage_tagged_dim5_minus9": n_tagged,
        "n_mpp_boundary_dim_le3": n_boundary,
        "n_other": n_total - n_tagged - n_boundary,
    }
