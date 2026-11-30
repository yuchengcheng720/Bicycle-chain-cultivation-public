# -*- coding: utf-8 -*-
"""clifft compilation and sampling driver (for postselection programs).

Contract:
- compile(postselection_mask=...) uses the flat 0/1 mask precomputed on the stim side;
- programs carrying a postselection mask must not use clifft.sample(); use sample_survivors;
- results are counters: total_shots / passed_shots / discards / logical_errors /
  observable_ones (surviving rows are not kept, keep_records=False);
- seed reproducibility: changing threads leaves rows unchanged; changing batch_size changes
  rows -> the whole project pins one BATCH_POLICY and records it in the manifest.
- normalize_syndromes uses the default False (all detectors of the noiseless circuit are 0;
  both choices are equivalent).
"""
import time
from dataclasses import dataclass, field

import clifft

# The project-wide single seeded-execution policy (must be recorded in the manifest; any change
# breaks cross-run comparability)
BATCH_POLICY = {"threads": "auto", "batch_size": "auto"}


@dataclass
class RunOutcome:
    """Complete counters and identity of one sample_survivors run."""
    shots: int
    passed_shots: int
    discards: int
    logical_errors: int
    observable_ones: int
    seed: int
    seconds: float
    batch_policy: dict = field(default_factory=lambda: dict(BATCH_POLICY))


def compile_program(t_text: str, postselection_mask: list[int]) -> clifft.Program:
    """Compile the T-version circuit text; fail fast if the mask length does not match."""
    prog = clifft.compile(t_text, postselection_mask=postselection_mask)
    if prog.num_detectors != len(postselection_mask):
        raise AssertionError(
            f"mask length {len(postselection_mask)} != clifft detector count {prog.num_detectors}"
        )
    return prog


def run_survivors(prog: clifft.Program, *, shots: int, seed: int) -> RunOutcome:
    """Sample survivor counts under the project-pinned batch policy."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    t0 = time.perf_counter()
    r = clifft.sample_survivors(prog, shots=shots, seed=seed, **BATCH_POLICY)
    seconds = time.perf_counter() - t0
    outcome = RunOutcome(
        shots=int(r.total_shots),
        passed_shots=int(r.passed_shots),
        discards=int(r.discards),
        logical_errors=int(r.logical_errors),
        observable_ones=[int(x) for x in r.observable_ones],
        seed=seed,
        seconds=seconds,
    )
    if outcome.passed_shots + outcome.discards != outcome.shots:
        raise AssertionError("count conservation failed: passed + discards != total")
    if outcome.logical_errors > outcome.passed_shots:
        raise AssertionError("logical_errors exceeds the number of survivors")
    return outcome
