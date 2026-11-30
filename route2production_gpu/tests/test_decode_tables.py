# -*- coding: utf-8 -*-
"""Table construction check (pure CPU): relay/tables/edge_tables.RelayTables.

The production tables (production Hfull, the seven production Relay-BP parameters, block 256) are
pinned by a sha256 digest over every table array (name, dtype, shape and bytes). The digest was
recorded when RelayTables was checked byte for byte against the patched tridec Triton classes the
tables were extracted from; that comparison needs torch/triton and the tridec snapshot and is not
part of this suite. Structure invariants that do not depend on any reference are checked as well.

Run (from the repository root): python -m pytest route2production_gpu/tests/test_decode_tables.py -q
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from route2production_gpu._paths import ASSETS
from route2production_gpu.relay.tables.edge_tables import RelayTables

DATA = ASSETS / "relay_out" / "data.npz"

# production relay seven params + dtype (relay_gpu.PROD_KW) and block
PROD = dict(gamma0=0.2, pre_iter=60, num_sets=500, set_max_iter=60,
            gamma_dist_interval=(-0.24, 0.48), stop_nconv=5, alpha=0.85,
            dtype="float32")

_ATTRS = ("_lam_np", "_wllr_np", "_edge_bit_np", "_cedge_np", "_deg_c_np",
          "_erow_np", "_bedge_np")


def _small_case(seed=7, C=37, N=91):
    rng = np.random.default_rng(seed)
    H = (rng.random((C, N)) < 0.12).astype(np.uint8)
    H[np.arange(C), rng.integers(0, N, C)] = 1          # at least one 1 per row
    H[rng.integers(0, C, N), np.arange(N)] = 1          # at least one 1 per column
    pri = rng.uniform(1e-4, 0.2, N)
    return sp.csr_matrix(H), pri


def test_invariants_without_source():
    """Structure invariants (trailing padding, CSR round trip, gamma seed)."""
    H, pri = _small_case(seed=3)
    n = RelayTables(H, pri, block=8, **dict(PROD, num_sets=4))
    v = n._bedge_np >= 0
    assert not (~v[:, :-1] & v[:, 1:]).any()            # in-row trailing padding
    assert int(v.sum()) == n.n_edges == int(np.asarray(H.sum()))
    g = n.mega_arrays()[6]
    assert g.shape == (5, n.n_bits) and g.dtype == np.float32
    assert np.all(g[0] == np.float32(0.2))
    r = np.random.default_rng((12345, 3)).uniform(-0.24, 0.48, n.n_bits)
    assert g[3].tobytes() == r.astype(np.float32).tobytes()


# ---------------------------------------------------------------------- #
# table sha256 check (for GPU-machine re-checks)
# ---------------------------------------------------------------------- #
_MEGA_NAMES = ("ebit", "cedge_s", "cbit_s", "deg_s", "degmax", "order",
               "gamma_all", "wllr")


def tables_digest(attrs: dict) -> str:
    """{name: array} -> sha256 (sorted by name, each fed as name\\0dtype\\0shape\\0bytes)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(attrs):
        a = np.ascontiguousarray(np.asarray(attrs[k]))
        h.update(f"{k}\0{a.dtype.str}\0{a.shape}\0".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def relay_tables_attrs(n) -> dict:
    """A RelayTables instance -> every array the gate compares (_ATTRS + _cbit_np + mega_arrays)."""
    out = {a: getattr(n, a) for a in _ATTRS + ("_cbit_np",)}
    out.update({f"mega.{nm}": x for nm, x in zip(_MEGA_NAMES, n.mega_arrays())})
    return out


#: table digest of the production Hfull + seven params + block=256 (computed by RelayTables; the same
#: digest was obtained from the source RelayBpMegaTriton tables when the two were compared byte for byte).
RELAY_TABLES_PROD_SHA256 = "bb22421b09afb41b58c50a9f0085b23ad24df77d91dd1c058db83ace5a816ded"


@pytest.mark.skipif(not DATA.exists(), reason="assets/relay_out/data.npz absent")
def test_relay_tables_production_digest():
    d = np.load(DATA, allow_pickle=True)
    n = RelayTables(d["Hfull"].item(), d["priors_full"], block=256, **PROD)
    got = tables_digest(relay_tables_attrs(n))
    assert got == RELAY_TABLES_PROD_SHA256, got
