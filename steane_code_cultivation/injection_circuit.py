# -*- coding: utf-8 -*-
"""Construction of the d=3 color-code (Steane) injection + cultivation circuit (three styles ×
noiseless/noisy).

The upstream circuit-construction code is inlined into `_vendor/` in the same directory (a trimmed
copy of cultiv/gen from Gidney's zenodo 2409.17595; provenance and trimming are documented in
_vendor/PROVENANCE.md) — this module does not depend on any external read-only path.

Noise recipe: uniform depolarizing(p), with the MPP boundary sections noise-free (same recipe as the
baselines' *_noisy.stim; byte-level comparison in tests/test_injection_circuit_byte_level.py).

Formal-circuit defaults: check="zflag" (Chan 2609.17706 fig. 8 Z flag) and schedule="compact"
(rule-5 rescheduling, see circuit_schedule.py). Noise on compact circuits
is written directly per rules 1-6 of the "noise and scheduling conventions" in
switching/README.md (make_noisy_circuit dispatches to CompactCircuit.rule_noisy automatically;
the step-by-step audit is in noise_audit.py), and its stim DEM is item-by-item equal to that of the
gen noising of the same circuit (tests/test_formal_circuit.py). Noising of the gen schedule uses gen.
The configuration check="double", schedule="gen" (Gidney's double check on the gen schedule) is
reached by passing both explicitly (LEGACY_CHECK / LEGACY_SCHEDULE); the six byte-level baselines
in tests/baseline/ and the sha gates of test_check_variants pass them explicitly.
"""
import sys
from pathlib import Path

import stim

import circuit_schedule as _schedule

# put _vendor on sys.path (idempotent) so that `import gen` / `import cultiv` resolve to the inlined copy
_VENDOR = Path(__file__).resolve().parent / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

INJECT_STYLES = ("degenerate", "bell", "unitary")
DEFAULT_INJECT_STYLE = "unitary"  # unitary injection has the best quality -> default style (all three styles parameterized)
DEFAULT_BASIS = "Y"               # T-state cultivation uses the Y observable channel
NOISE_MODELS = ("uniform",)         # uniform = the main-text model
CHECKS = ("double", "zflag", "single2")  # d=3 check: double = vendored Gidney; zflag / single2 see check_variants.py
DEFAULT_CHECK = "zflag"           # default for the formal circuits
LEGACY_CHECK = "double"           # the double + gen configuration of tests/baseline/
SCHEDULES = _schedule.SCHEDULES   # ("gen", "compact")
DEFAULT_SCHEDULE = _schedule.DEFAULT_SCHEDULE   # "compact"
LEGACY_SCHEDULE = _schedule.LEGACY_SCHEDULE     # "gen"


def make_cultivation_circuit(
    *,
    inject_style: str = DEFAULT_INJECT_STYLE,
    dcolor: int = 3,
    basis: str = DEFAULT_BASIS,
    check: str = DEFAULT_CHECK,
    schedule: str = DEFAULT_SCHEDULE,
) -> stim.Circuit:
    """Noiseless injection + cultivation circuit (with the add_mpp_boundaries detector structure).

    check: the d=3 check construction. "zflag" (default) = the Z-flag double check of Chan
    arXiv:2609.17706 §6; "double" = the vendored Gidney double cat check (does not go through
    check_variants; byte-identical to before the change);
    "single2" = two long single checks in series (Chan §6). zflag / single2 are defined only for
    dcolor=3; see check_variants.py.

    schedule: "compact" (default) = reschedule the gen-scheduled noiseless circuit under rule 5
    (circuit_schedule.py), defined only for (unitary, double|zflag); "gen" = the gen schedule
    unchanged (the double + gen configuration, and bell / degenerate / single2).
    """
    if inject_style not in INJECT_STYLES:
        raise ValueError(f"inject_style must be one of {INJECT_STYLES}, got {inject_style!r}")
    if check not in CHECKS:
        raise ValueError(f"check must be one of {CHECKS}, got {check!r}")
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if schedule == "compact" and (inject_style, check) not in _schedule.COMPACT_SUPPORTED:
        raise NotImplementedError(
            f"schedule='compact' is defined only for {_schedule.COMPACT_SUPPORTED}, got ({inject_style!r}, {check!r}); "
            "pass schedule='gen' explicitly for the other combinations")
    if check != "double":
        if dcolor != 3:
            raise NotImplementedError(f"check={check!r} is defined only for dcolor=3")
        import check_variants
        circuit = check_variants.make_inject_and_cultivate_circuit_d3(
            inject_style=inject_style, check=check, basis=basis)
    else:
        import cultiv
        circuit = cultiv.make_inject_and_cultivate_circuit(
            dcolor=dcolor, inject_style=inject_style, basis=basis
        )
    return _schedule.apply_schedule(circuit, schedule)


#: Noise-writing descriptions for manifest records (per schedule)
NOISE_WRITING = {
    "compact": 'rules-1-6-direct: switching/README.md noise-and-schedule conventions; rules 1-6 written directly on the compact step table (circuit_schedule.CompactCircuit.rule_noisy): prepared-but-unmeasured qubits with no operation in this step get DEPOLARIZE1(p); after CX DEPOLARIZE2(p); after R/RX X/Z_ERROR(p); before M/MX X/Z_ERROR(p) (measurement has no parameter); after single-qubit gates DEPOLARIZE1(p); unprepared and already-measured qubits get no noise; head/tail MPP boundaries get no noise',
    "gen": 'gen-uniform_depolarizing: vendored gen NoiseModel.uniform_depolarizing(p).noisy_circuit_skipping_mpp_boundaries (legacy circuit notation)',
}


def noise_writing(schedule: str, noise: str = "uniform") -> str:
    """The noise writing actually used for this (schedule, noise) combination (for manifest records)."""
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")
    return NOISE_WRITING[schedule]


def make_noisy_circuit(circuit: stim.Circuit, *, p: float = 1e-3, noise: str = "uniform") -> stim.Circuit:
    """Noised version (MPP boundaries noise-free).

    - compact circuits (the CompactCircuit returned by make_cultivation_circuit(schedule="compact")):
      noise written directly per rules 1-6 (see the module docstring and circuit_schedule._emit);
    - everything else (gen schedule): gen noising — uniform depolarizing(p).
    Compact circuits that lost the step table (e.g. a plain stim.Circuit from .copy() or rebuilt from
    text) are refused for noising (ValueError) instead of silently falling back to the gen writing."""
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}, got {noise!r}")
    if isinstance(circuit, _schedule.CompactCircuit):
        return circuit.rule_noisy(p, noise=noise)
    if _schedule.is_compact_form(circuit):
        raise ValueError("this circuit is in compact-scheduled form but not a CompactCircuit (the step table is "
                         "lost, e.g. via .copy() or rebuilt from text); rules-direct noising is impossible — use the "
                         "return value of make_cultivation_circuit(schedule='compact') directly")
    return _gen_noisy(circuit, p=p)


def _gen_noisy(circuit: stim.Circuit, *, p: float) -> stim.Circuit:
    """gen-writing noising (gen-schedule circuits; tests also use it to build the gen-noised
    version of compact circuits for DEM comparison)."""
    import gen
    noise_model = gen.NoiseModel.uniform_depolarizing(p)
    return noise_model.noisy_circuit_skipping_mpp_boundaries(circuit)


def circuit_text(circuit: stim.Circuit) -> str:
    """stim circuit -> canonical LF text (the byte form of str(circuit), used for hashing and
    comparison)."""
    return str(circuit)


def save_circuit_text(text: str, path: Path) -> None:
    """Write to disk per the baseline convention (explicit CRLF; byte form matches the baseline
    .stim files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(text)


def normalize_eol(data: bytes) -> bytes:
    """CRLF -> LF normalization (the baseline files were written in Windows text mode; comparisons
    are always done after normalizing)."""
    return data.replace(b"\r\n", b"\n")
