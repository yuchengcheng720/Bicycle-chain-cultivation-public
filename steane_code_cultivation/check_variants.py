# -*- coding: utf-8 -*-
"""Repair variants of the d=3 cultivation check.

Background: Chan, Strikis, Sun, Cai arXiv:2609.17706 show that Gidney's d=3 double check has fault
distance 2 under a true T (an X on a data qubit spreads via CX onto the ancilla measured away by MX,
then through the T layer becomes a multi-qubit Clifford error that passes with probability 1/4 and
causes a logical error; see also X3+Y9 in Wan & Zapirain arXiv:2609.18922 §2.2.1). This module
provides two repairs, as non-default values of
`injection_circuit.make_cultivation_circuit(check=...)`:

- "double": the vendored Gidney double cat check, **not routed through this module** (byte-level
  invariance is guaranteed by tests).
- "zflag" (the injection_circuit default, paired with schedule="compact"): the Z-flag double check of
  Chan §6 fig. 8. Two flag qubits (coordinates (1.5,0.5) and (2.5,0.5), initialized |0⟩, measured at
  the end); 2 CX layers inserted before the forward tree and 2 symmetric layers after the reverse
  tree (+4 layers total): flag a attaches to data 3 and 5, flag b to data 5 and ancilla 9.
  Gate order is taken from the Crumble circuit of fig. 8 in the paper; qubit indices are mapped by
  coordinate to the vendored numbering (the two share the same geometry).
- "single2": **two** long single checks in series. Chan §6 says verbatim "replace the double check
  with two short or long single checks"; Sahay arXiv:2509.05212 §B.3.c likewise uses two consecutive
  long single checks. A single long single check follows the "minimally modified long single-check
  version" of Chan §6: 12 ancillas prepare a GHZ state (R/CX layer by layer), each of 7 ancillas
  applies one CX to a data qubit, decoding measures each ancilla individually (Z basis) to check the
  cat, and the root MX yields one H̄+ measurement. Done only once, the fault distance under the S
  surrogate is just 2 (injected logical error + flipped root MX, verified with stim), so no
  single-shot variant is provided. The data qubits of the paper's circuit are mapped to vendored
  numbering by stabilizer structure; the ancilla qubits get fresh indices, with coordinates shifted
  to x ≥ 10 (no overlap with the injection-block qubits). S/S† on the data uses the vendored uniform
  S_DAG…S sandwich (the paper groups S/S†; the two measure different H± products; the uniform form
  matches the vendored double check and injection-block conventions).

Only the noiseless S-version circuit is constructed here (same convention as vendored; T mode is
rewritten by exact_t_mode); noise is added by injection_circuit.make_noisy_circuit; scheduling
(gen unchanged / compact rescheduled) is applied by injection_circuit via circuit_schedule after
this module's output.
"""
from __future__ import annotations

import sys
from pathlib import Path

import stim

_VENDOR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

CHECKS = ("double", "zflag", "single2")
DEFAULT_CHECK = "zflag"           # matches injection_circuit.DEFAULT_CHECK (paired with schedule="compact")

# Extra resources of each variant relative to the vendored double check (whole-circuit integers for
# the unitary style; layer count = number of TICK layers containing CX).
# single2's 12 ancillas sit on fresh coordinates, not reused from the injection block, so the circuit
# gains +11 qubits (the check's own ancillas: 12 vs 6).
CHECK_RESOURCES = {
    "double": {"num_qubits": 15, "extra_qubits": 0, "check_cx_layers": 8, "extra_cx_layers": 0, "extra_cx_gates": 0},
    "zflag": {"num_qubits": 17, "extra_qubits": 2, "check_cx_layers": 12, "extra_cx_layers": 4, "extra_cx_gates": 8},
    "single2": {"num_qubits": 26, "extra_qubits": 11, "check_cx_layers": 26, "extra_cx_layers": 18, "extra_cx_gates": 34},
}

_DATA_COORDS = """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(1, 1) 3
        QUBIT_COORDS(2, 1) 5
        QUBIT_COORDS(2, 3) 7
        QUBIT_COORDS(3, 0) 8
        QUBIT_COORDS(3, 2) 10
        QUBIT_COORDS(4, 0) 11
"""

_BOUNDARY_IN = """
        #!pragma POLYGON(0,0,1,0.25) 8 11 10 5
        #!pragma POLYGON(0,1,0,0.25) 7 10 5 3
        #!pragma POLYGON(1,0,0,0.25) 3 5 8 0
        TICK
        MPP Y0*Y8*Y11*Y10*Y7*Y5*Y3
        TICK
        MPP X8*X0*X3*X5
        TICK
        MPP X3*X5*X10*X7
        TICK
        MPP X11*X8*X5*X10
        TICK
        MPP Z8*Z0*Z3*Z5
        TICK
        MPP Z7*Z10*Z5*Z3
        TICK
        MPP Z11*Z8*Z5*Z10
        TICK
"""

# Z-flag double check (Chan fig. 8). Differences from the vendored double check: +QUBIT 13, 14; R 13 14;
# 2 layers before the forward tree (CX 3 13 5 14 / CX 5 13 9 14) and 2 symmetric layers after the
# reverse tree; M 13 14 + 2 flag detectors;
# the rec offsets of the subsequent detectors shift along with the 2 new measurements (MX 5 moves
# from -7/-8 to -9/-10, the initial X stabilizers from -14 to -16).
_ZFLAG_TEXT = """
        QUBIT_COORDS(0, 0) 0
        QUBIT_COORDS(0, 1) 1
        QUBIT_COORDS(1, 0) 2
        QUBIT_COORDS(1, 1) 3
        QUBIT_COORDS(2, 0) 4
        QUBIT_COORDS(2, 1) 5
        QUBIT_COORDS(2, 2) 6
        QUBIT_COORDS(2, 3) 7
        QUBIT_COORDS(3, 0) 8
        QUBIT_COORDS(3, 1) 9
        QUBIT_COORDS(3, 2) 10
        QUBIT_COORDS(4, 0) 11
        QUBIT_COORDS(4, 1) 12
        QUBIT_COORDS(1.5, 0.5) 13
        QUBIT_COORDS(2.5, 0.5) 14
""" + _BOUNDARY_IN + """
        RX 12 9 4 2 6 1
        TICK
        S_DAG 0 3 5 7 8 10 11
        TICK
        CX 1 0 9 8 6 7 4 5 2 3 12 11
        R 13 14
        TICK
        CX 3 13 5 14
        TICK
        CX 5 13 9 14
        TICK
        CX 3 1 5 6 9 12
        TICK
        CX 5 3 9 10
        TICK
        CX 5 9
        TICK
        MX 5
        DETECTOR(0, 0, 0) rec[-1] rec[-8]
        TICK
        RX 5
        TICK
        CX 5 9
        TICK
        CX 5 3 9 10
        TICK
        CX 3 1 5 6 9 12
        TICK
        CX 5 13 9 14
        TICK
        CX 3 13 5 14
        TICK
        CX 1 0 9 8 6 7 12 11 4 5 2 3
        M 13 14
        DETECTOR(1.5, 0.5, 1) rec[-2]
        DETECTOR(2.5, 0.5, 1) rec[-1]
        TICK
        S 5 10 11 8 7 3 0
        TICK
        MX 12 9 4 2 6 1
        DETECTOR(4, 1, 1) rec[-6]
        DETECTOR(3, 1, 1) rec[-5]
        DETECTOR(2, 1, 1) rec[-4] rec[-9]
        DETECTOR(1, 0, 1) rec[-3]
        DETECTOR(2, 2, 1) rec[-2]
        DETECTOR(0, 1, 1) rec[-1]
        TICK
        MPP X8*X0*X3*X5
        DETECTOR(3, 0, 2) rec[-1] rec[-10] rec[-16]
        TICK
        MPP X7*X10*X5*X3
        DETECTOR(1, 1, 3) rec[-1] rec[-11] rec[-16]
        TICK
        MPP X11*X8*X5*X10
        DETECTOR(4, 0, 4) rec[-1] rec[-12] rec[-16]
        TICK
        MPP Z8*Z0*Z3*Z5
        DETECTOR(3, 0, 5) rec[-1] rec[-16]
        TICK
        MPP Z7*Z10*Z5*Z3
        DETECTOR(2, 3, 6) rec[-1] rec[-16]
        TICK
        MPP Z11*Z8*Z5*Z10
        DETECTOR(4, 0, 7) rec[-1] rec[-16]
        TICK
        MPP Y0*Y8*Y11*Y10*Y7*Y5*Y3
        OBSERVABLE_INCLUDE(0) rec[-1] rec[-8] rec[-9] rec[-12] rec[-13]
"""

# One long single check (single2 uses it twice; Chan §6 Crumble circuit, "minimally modified long
# single-check version").
# Paper indices -> vendored: data 6->5, 2->0, 10->7, 12->11, 1->3, 7->8, 5->10 (the three stabilizers
# A/B/C correspond one-to-one; the code is automorphic);
# ancillas 0,3,4,8,9,11,13,14,15,16,17,18 -> 13..24 (coordinates = paper coordinates + (10, 0)).
_SINGLE_TEXT = _DATA_COORDS + """
        QUBIT_COORDS(10, 0) 13
        QUBIT_COORDS(10, 4) 14
        QUBIT_COORDS(11, 0) 15
        QUBIT_COORDS(11, 4) 16
        QUBIT_COORDS(12, 0) 17
        QUBIT_COORDS(12, 2) 18
        QUBIT_COORDS(12, 4) 19
        QUBIT_COORDS(13, 0) 20
        QUBIT_COORDS(13, 1) 21
        QUBIT_COORDS(13, 2) 22
        QUBIT_COORDS(13, 3) 23
        QUBIT_COORDS(13, 4) 24
""" + _BOUNDARY_IN + """
        R 23
        RX 22
        TICK
        CX 22 23
        R 24 21
        TICK
        CX 23 24 22 21
        R 20 19 18
        TICK
        CX 21 20 24 19 22 18
        R 16 17
        TICK
        CX 20 17 19 16
        R 15 14
        TICK
        CX 16 14 17 15
        R 13
        TICK
        CX 15 13
        S_DAG 0 3 5 7 8 10 11
        TICK
        CX 16 8 19 11 15 10 17 7 18 5 13 3 14 0
        TICK
        CX 15 13
        S 5 10 11 8 7 3 0
        TICK
        CX 16 14 17 15
        M 13
        DETECTOR(10, 0, 1) rec[-1]
        TICK
        CX 20 17 19 16
        M 15 14
        DETECTOR(11, 0, 2) rec[-2]
        DETECTOR(10, 4, 2) rec[-1]
        TICK
        CX 21 20 24 19 22 18
        M 17 16
        DETECTOR(12, 0, 3) rec[-2]
        DETECTOR(11, 4, 3) rec[-1]
        TICK
        CX 23 24 22 21
        M 20 18 19
        DETECTOR(13, 0, 4) rec[-3]
        DETECTOR(12, 2, 4) rec[-2]
        DETECTOR(12, 4, 4) rec[-1]
        TICK
        CX 22 23
        M 21 24
        DETECTOR(13, 1, 5) rec[-2]
        DETECTOR(13, 4, 5) rec[-1]
        TICK
        M 23
        MX 22
        DETECTOR(13, 3, 6) rec[-2]
        DETECTOR(0, 1, 6) rec[-1] rec[-19]
        TICK
        MPP X8*X0*X3*X5
        DETECTOR(3, 0, 7) rec[-1] rec[-19]
        TICK
        MPP X3*X5*X10*X7
        DETECTOR(1, 1, 8) rec[-1] rec[-19]
        TICK
        MPP X11*X8*X5*X10
        DETECTOR(4, 0, 9) rec[-1] rec[-19]
        TICK
        MPP Z8*Z0*Z3*Z5
        DETECTOR(3, 0, 10) rec[-1] rec[-19]
        TICK
        MPP Z7*Z10*Z5*Z3
        DETECTOR(2, 3, 11) rec[-1] rec[-19]
        TICK
        MPP Z11*Z8*Z5*Z10
        DETECTOR(4, 0, 12) rec[-1] rec[-19]
        TICK
        MPP Y0*Y8*Y11*Y10*Y7*Y5*Y3
        OBSERVABLE_INCLUDE(0) rec[-1] rec[-8]
"""


def _chunk_from_text(text: str):
    import gen
    chunk = gen.Chunk.from_circuit_with_mpp_boundaries(stim.Circuit(text))
    return chunk.with_flag_added_to_all_flows("stage=cultivation")


def make_check_chunks_d3(check: str) -> list:
    """List of d=3 check chunks (gen.Chunk, tagged stage=cultivation). The last chunk's obs flow is
    the circuit's observable; the earlier chunks (single2's first check) have their obs flows turned
    into det flows, forming a "the two checks agree" detector with the next chunk's root MX."""
    if check == "double":
        from cultiv._construction._cultivation_stage import make_chunk_d3_double_cat_check
        return [make_chunk_d3_double_cat_check()]
    if check == "zflag":
        return [_chunk_from_text(_ZFLAG_TEXT)]
    if check == "single2":
        return [_chunk_from_text(_SINGLE_TEXT).with_obs_flows_as_det_flows(), _chunk_from_text(_SINGLE_TEXT)]
    raise ValueError(f"check must be one of {CHECKS}, got {check!r}")


def make_inject_and_cultivate_circuit_d3(*, inject_style: str, check: str, basis: str = "Y") -> stim.Circuit:
    """Same as vendored cultiv.make_inject_and_cultivate_circuit(dcolor=3, ...), only replacing the
    final check chunk with the check variant.

    For check="double" the chunk list is item-by-item identical to vendored
    make_inject_and_cultivate_chunks_d3; the default path does not go through here
    (injection_circuit calls vendored directly) — double is provided for cross-checking only.
    """
    import gen
    from cultiv._construction._color_code import make_color_code, make_chunk_color_code_superdense_cycle
    from cultiv._construction._injection_stage import (
        make_chunk_d3_init_unitary, make_chunk_d3_init_degenerate_teleport, make_chunk_d3_init_bell_pair_growth,
        injection_circuit_with_rewritten_injection_rotation)
    from cultiv._construction._integration import flow_to_extra_coords

    if check not in CHECKS:
        raise ValueError(f"check must be one of {CHECKS}, got {check!r}")
    check_chunks = make_check_chunks_d3(check)
    if inject_style == "unitary":
        chunks = [make_chunk_d3_init_unitary().with_obs_flows_as_det_flows(), *check_chunks]
    elif inject_style in ("degenerate", "bell"):
        init = (make_chunk_d3_init_degenerate_teleport if inject_style == "degenerate"
                else make_chunk_d3_init_bell_pair_growth)
        chunks = [
            init().with_obs_flows_as_det_flows(),
            make_chunk_color_code_superdense_cycle(make_color_code(3, obs_location="all"), obs_basis="Y")
            .with_obs_flows_as_det_flows().with_flag_added_to_all_flows("stage=cultivation"),
            *check_chunks,
        ]
    else:
        raise ValueError(f"unknown inject_style: {inject_style!r}")
    layer_circuit = gen.LayerCircuit.from_stim_circuit(gen.compile_chunks_into_circuit(
        chunks, add_mpp_boundaries=True, flow_to_extra_coords_func=flow_to_extra_coords))
    result = layer_circuit.with_locally_optimized_layers().to_stim_circuit()
    if basis == "X":
        result = injection_circuit_with_rewritten_injection_rotation(result, turns=1)
    elif basis != "Y":
        raise NotImplementedError(f"{basis=}")
    return result
