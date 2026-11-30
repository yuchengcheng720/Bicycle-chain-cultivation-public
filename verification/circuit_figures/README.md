# Circuit figures

Generators for the two structure-asserting circuit figures: the stage-1
(Steane-code injection) schedule and the double-check circuit. Each script
asserts structural invariants on the way (qubit/step counts, detector
classification, connection tables) and writes a TikZ/LaTeX source into
`out/` next to itself (`out/stage1_circuit.tex`, `out/double_check_circuit.tex`).
With `--report`, either script prints the circuit facts it reads (qubit
roles, gate counts, detector classes, cat-tree structure) to the screen
instead and writes nothing.

- `gen_stage1_circuit.py` — stage-1 circuit: the layers, the injection and
  cultivation steps, the Z-flag schedule. Reads the stage-1 formal batch
  data `data/stage1/unitary-T-zflag-compact-shots10000000000-formal-seed20261019/`
  (the manifest-pinned noiseless circuit and the sampled exact-T text) and
  draws every gate from those files (the data directory ships with the
  repository).
- `gen_double_check_circuit.py` — double-check circuit built from the
  repository-root `switching` module's `catm3z_context` and
  `CAT_SPREAD0`/`CAT_TREES` constants.

Run them from this directory; artifacts land in `out/` next to the scripts
(created on demand, nothing written outside this directory):

```
cd verification/circuit_figures
python gen_stage1_circuit.py        # reads the data/stage1 batch data
python gen_double_check_circuit.py
python -m pytest tests -q           # runs both in a scratch copy
                                    # (stage-1 skips if data/stage1 is absent)
```
