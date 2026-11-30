# -*- coding: utf-8 -*-
"""Gate: T-mode rewrite structure self-check + noiseless determinism gate.

Determinism gate criterion: with the noiseless S->T circuit and the full mask,
clifft sample_survivors must give 0 discards and 0 logical errors -- when the
cultivation schedule is coherent the frame absorbs all the magic, and every
detector channel passes deterministically.
"""
import re

import pytest
import stim

from conftest import INJECT_STYLES, LEGACY
import injection_circuit as circuits
import postselection_mask as postselect
import clifft_simulator as simulate
import exact_t_mode as tmode

NOISELESS_SHOTS = 2000
SEED = 20260920


@pytest.mark.parametrize("style", INJECT_STYLES)
def test_tmode_structure(style):
    s_text = circuits.circuit_text(circuits.make_cultivation_circuit(inject_style=style, **LEGACY))
    report = tmode.tmode_report(s_text)
    assert report["n_y_groups"] >= 1, "at least one Y check channel (observable)"
    t_text = tmode.to_t_mode_text(s_text)

    # Seed-gate replacement is exhaustive: no S/S_DAG gate tokens remain; T/T_DAG count = original S/S_DAG + sandwiches
    assert not re.search(r"\bS\b|\bS_DAG\b", t_text), "unreplaced S seed gates remain"
    n_t = len(re.findall(r"^T(?:\s|$)", t_text, flags=re.M))
    n_tdag = len(re.findall(r"^T_DAG(?:\s|$)", t_text, flags=re.M))
    n_s = len(re.findall(r"^S(?:\s|$)", s_text, flags=re.M))
    n_sdag = len(re.findall(r"^S_DAG(?:\s|$)", s_text, flags=re.M))
    assert n_t == n_s + report["n_y_groups"], (n_t, n_s, report["n_y_groups"])
    assert n_tdag == n_sdag + report["n_y_groups"], (n_tdag, n_sdag, report["n_y_groups"])

    # detector/observable text is unchanged line by line (rec offset semantics preserved)
    det_s = [l for l in s_text.splitlines() if l.startswith(("DETECTOR", "OBSERVABLE_INCLUDE"))]
    det_t = [l for l in t_text.splitlines() if l.startswith(("DETECTOR", "OBSERVABLE_INCLUDE"))]
    assert det_s == det_t


@pytest.mark.parametrize("style", INJECT_STYLES)
def test_noiseless_determinism_gate(style):
    """Noiseless determinism gate (both S and T versions must give 0 discards, 0 errors)."""
    noiseless = circuits.make_cultivation_circuit(inject_style=style, **LEGACY)
    s_text = circuits.circuit_text(noiseless)
    t_text = tmode.to_t_mode_text(s_text)
    mask = postselect.full_postselection_mask(noiseless)

    for mode, text in (("S", s_text), ("T", t_text)):
        prog = simulate.compile_program(text, mask)
        outcome = simulate.run_survivors(prog, shots=NOISELESS_SHOTS, seed=SEED)
        assert outcome.discards == 0, f"{style}/{mode}: noiseless circuit must not discard shots"
        assert outcome.logical_errors == 0, f"{style}/{mode}: noiseless circuit must not have logical errors"
        assert outcome.passed_shots == NOISELESS_SHOTS


def test_mask_len_matches_clifft_program():
    """S-version stim detector count == T-version clifft detector count (precondition for mask alignment)."""
    s_text = circuits.circuit_text(circuits.make_cultivation_circuit(inject_style="unitary", **LEGACY))
    t_text = tmode.to_t_mode_text(s_text)
    n_stim_det = stim.Circuit(s_text).num_detectors
    mask = [1] * n_stim_det
    prog = simulate.compile_program(t_text, mask)  # a length mismatch trips the assertion inside compile_program
    assert prog.num_detectors == n_stim_det
