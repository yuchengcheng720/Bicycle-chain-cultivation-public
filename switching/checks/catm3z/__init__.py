"""Regression acceptance tooling for the route 2 check="catm3z" (cat-state three-tree double check).

- circuits.py: builds the clifft / stim circuits and meta (same meta fields as the pinned reference
  circuit set: step_labels, tick_offset, roles, detector_layer, num_detectors, num_observables,
  params...), with a p=0 stim determinism check.
- proof.py: protocol-level proof (ordering, GF(2) back-substitution, stim tableau on 200 random
  states).
- noise_audit.py: step-by-step, qubit-by-qubit noise audit R1-R6 (uniform noise model).
- gate_brute.py / w2_drv.py / w3x_all.py (+ w3lin.py) / mk_checkonly_acc.py / p0.py: magna
  exact-decision stages, chained as subprocesses by ../catm3z_verify.py.

This package imports only modules shipped in this repository; magna_fast and to_magna come from
magna_accel/.
"""
