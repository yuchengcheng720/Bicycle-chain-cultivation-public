# Verification

Machine checks that back the paper's statements, split by level:

- `code_level/` — algebraic and enumerative checks of the appendices
  (lemma ranks, footprints, distances, embedding searches, proof checks).
- `circuit_level/` — machine checks of the paper's circuit-level statements (minimum fault counts, distance deltas, check-segment budgets, stage-1 exact enumerations, volumes).
- `circuit_figures/` — generators that draw and structurally assert the
  stage-1 and double-check circuits.

Each subdirectory has its own README and a pytest suite. The READMEs of
`code_level/` and `circuit_level/` map each check to its paper location,
method, command, expected output and runtime; that of `circuit_figures/`
lists the generators and their commands.
