# bc_algebra — shared BC(l, m) algebra layer

Algebra shared by the circuit packages of this repository. Nothing here imports stim or any
other simulator; the only dependency is numpy.

## Contents

| File | What it provides |
|---|---|
| `bc_code.py` | Bicycle-chain code BC(l, m): check matrix `H = [A \| A^T]`, rings (the 2l logical operator pairs), the co-oriented Steane block layout, and machine checks of the code parameters |
| `gf2.py` | Dense GF(2) linear algebra helpers (uint8 numpy): RREF, rank, nullspace, left nullspace, rowspace membership, left solve |

Route 1 of the paper switches into BC(3,7) = [[42,6,6]]; route 2 uses BC(5,7) and BC(5,13).
`BC_L = 3`, `BC_M = 7` are the function defaults, but the circuit packages always pass l and m
explicitly. `check_matrix` generalises: `check_matrix(3, 13)` is the (39, 78) matrix of the
[[78,6,10]] code listed in Table I of the paper.

## Import convention

`bc_code.py` imports its sibling `gf2` as a top-level module, so put this directory on
`sys.path` (the same convention the other packages of this repository use):

```python
import sys
sys.path.insert(0, "<repo>/bc_algebra")     # or a relative path
from bc_code import check_matrix, machine_check, BC_L, BC_M
import gf2
```

## Machine checks

`machine_check(3, 7)` verifies, as boolean fields of the returned `CodeCheck`:

- `H H^T = 0` (self-dual CSS; X and Z checks commute),
- every ring commutes with every check (`H R^T = 0`),
- rings are not in the check rowspace, are pairwise independent modulo it, and pair as
  `X_d · Z_d' = delta_{dd'}` (2l logical pairs),
- every check row has weight 8,

and reports `n = 42`, `k = n - 2*rank(H) = 6`. `code_distance_certificate(l, m, max_weight)`
additionally enumerates all qubit subsets up to `max_weight` and certifies that no non-trivial
logical operator of weight <= `max_weight` exists, returning a witness at the first weight where
one appears (`code_distance_certificate(3, 7, 5)["lower"] == 6`, matching the [[42,6,6]]
parameters; the enumeration cost grows combinatorially with `max_weight`).

## Stability note

The source files `bc_code.py` and `gf2.py` are hashed into the `code_sha256` ledger of the
switching formal-batch manifests (`switching/run/run_formal.py`), so any edit, formatting
included, changes the recorded hashes of new runs.
