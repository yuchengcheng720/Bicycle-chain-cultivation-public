# -*- coding: utf-8 -*-
# Derived from tridec (https://github.com/bledden/tridec), Copyright (c) the tridec
# authors (Blake Ledden), licensed under the Apache License, Version 2.0; see
# THIRD_PARTY_LICENSES/LICENSE.tridec. Source: a snapshot preceding tridec 0.2.2
# (its tanner.py is identical to 0.2.2) with a local dynamic-degree patch.
# Modified: the table-building parts of the Triton backend classes listed below
# were extracted and rewritten as pure numpy (torch tensor calls replaced by
# numpy), the Triton kernels and everything else were dropped, and the
# device upload was moved to the caller.
"""Relay-BP / sector-BP table construction (pure numpy, no torch/triton dependency).

The tables were originally built on the fly during construction by the patched tridec
Triton classes (the cbit section of ``RelayBpTriton.__init__`` + ``RelayBpMegaTriton.__init__`` and
``megakernel._sorted_checks`` + ``RelayBpTriton._gamma_for_leg`` +
the array part of ``RelayBpMegaTriton._mega_tensors``); production only uses the tables and never launches
those classes' Triton kernels. This module carries the table-building code over line by line as pure numpy;
the algorithm and the array bytes are unchanged; the device upload (torch.as_tensor(...).to(dev)) is the caller's job.

Provenance (tridec package files, paths relative to its tridec/ package):
  tanner.py:10-48                         tanner_adjacency (verbatim)
  backends/relay_triton.py:77-78          _P_LO/_P_HI
  backends/relay_triton.py:208-283        the numpy section of RelayBpTriton.__init__
  backends/relay_triton.py:426-437        _gamma_for_leg(torch.full/as_tensor → numpy)
  backends/megakernel.py:657-683          _sorted_checks
  backends/megakernel.py:797-804          the cbit construction
  backends/megakernel.py:833-857          the array assembly of _mega_tensors
The table bytes are pinned by tests/test_decode_tables.py.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# tridec: backends/relay_triton.py:77-78
_P_LO = 1e-12
_P_HI = 1 - 1e-12


def tanner_adjacency(H):
    """CSR (check->bit) + CSC (bit->check) adjacency (tanner.py:10-48 verbatim)."""
    H = np.asarray(H, dtype=np.uint8) % 2
    n_checks, n_bits = H.shape

    # CSR check->bit (row-major nonzeros, columns ascending within each row).
    rows, cols = np.nonzero(H)
    order = np.lexsort((cols, rows))           # sort by (row, then col)
    rows, cols = rows[order], cols[order]
    chk_ptr = np.zeros(n_checks + 1, dtype=np.int64)
    np.add.at(chk_ptr, rows + 1, 1)
    chk_ptr = np.cumsum(chk_ptr)
    chk_idx = cols.astype(np.int64)

    # CSC bit->check (col-major nonzeros, rows ascending within each col).
    order2 = np.lexsort((rows, cols))          # sort by (col, then row)
    rows2, cols2 = rows[order2], cols[order2]
    bit_ptr = np.zeros(n_bits + 1, dtype=np.int64)
    np.add.at(bit_ptr, cols2 + 1, 1)
    bit_ptr = np.cumsum(bit_ptr)
    bit_idx = rows2.astype(np.int64)

    return dict(
        n_checks=int(n_checks), n_bits=int(n_bits),
        check_to_bit_ptr=chk_ptr, check_to_bit_idx=chk_idx,
        bit_to_check_ptr=bit_ptr, bit_to_check_idx=bit_idx,
    )


class RelayTables:
    """Pure-numpy holder of the edge / lambda / wllr / gamma tables (attribute names identical to those
    of the tridec Triton classes; relay_native / sector_bpgpu read them by these names).

    Parameter semantics as ``RelayBpTriton.__init__`` (relay_triton.py:208-212) plus
    ``block`` (the megakernel degree-sorted block width; production relay passes 256)."""

    def __init__(self, H, priors, gamma0=0.1, pre_iter=80, num_sets=60,
                 set_max_iter=60, gamma_dist_interval=(-0.24, 0.66),
                 stop_nconv=5, alpha=1.0, gamma_seed=12345, dtype="float64",
                 block=256):
        # ---- relay_triton.py:213-283 (the numpy section line by line; the torch tensor lines not carried over) ----
        if sp.issparse(H):
            H = H.toarray()
        self.H = (np.asarray(H, dtype=np.uint8) % 2)
        self.n_checks, self.n_bits = self.H.shape
        self.dtype = str(dtype)
        self.gamma0 = float(gamma0)
        self.pre_iter = int(pre_iter)
        self.num_sets = int(num_sets)
        self.set_max_iter = int(set_max_iter)
        self.gamma_lo, self.gamma_hi = (float(gamma_dist_interval[0]),
                                        float(gamma_dist_interval[1]))
        self.stop_nconv = int(stop_nconv)
        self.ms = float(alpha)                  # alpha = min-sum scaling (oracle: 1.0)
        self.gamma_seed = int(gamma_seed)
        self.block = int(block)

        priors = np.asarray(priors, dtype=np.float64).reshape(-1)
        if priors.shape[0] != self.n_bits:
            raise ValueError(
                f"priors length {priors.shape[0]} != n_bits {self.n_bits}")
        p = np.clip(priors, _P_LO, _P_HI)
        _np_dt = np.float64 if self.dtype == "float64" else np.float32
        lam = np.log((1.0 - p) / p).astype(_np_dt)
        self._lam_np = lam
        # weight LLR for lowest-weight selection: w(e) = sum_v e_v * log((1-p)/p).
        self._wllr_np = np.log((1.0 - p) / p).astype(np.float64)

        # SHARED edge layout (CSR check->bit), check-major, cols ascending.
        tg = tanner_adjacency(self.H)
        chk_ptr = tg["check_to_bit_ptr"]
        edge_bit = tg["check_to_bit_idx"].astype(np.int64)
        self.n_edges = int(edge_bit.shape[0])
        self._edge_bit_np = edge_bit

        # padded per-row edge-index tables (the bp_triton "unroll" structure).
        chk_deg = np.diff(chk_ptr)
        self.MAXDEG_C = int(chk_deg.max())
        cedge = np.full((self.n_checks, self.MAXDEG_C), -1, dtype=np.int32)
        for c in range(self.n_checks):
            lo, hi = int(chk_ptr[c]), int(chk_ptr[c + 1])
            cedge[c, :hi - lo] = np.arange(lo, hi, dtype=np.int32)
        self._cedge_np = cedge
        self._deg_c_np = chk_deg.astype(np.int32)   # bc.patch

        bit_ptr = tg["bit_to_check_ptr"]
        bit_deg = np.diff(bit_ptr)
        self.MAXDEG_B = int(bit_deg.max())
        bit_to_check_idx = tg["bit_to_check_idx"].astype(np.int64)
        edge_check = np.repeat(np.arange(self.n_checks, dtype=np.int64),
                               np.diff(chk_ptr))
        self._erow_np = edge_check   # bc.patch: check id per edge for scatter parity
        edge_of = {(int(c), int(b)): i
                   for i, (c, b) in enumerate(zip(edge_check, edge_bit))}
        bedge = np.full((self.n_bits, self.MAXDEG_B), -1, dtype=np.int32)
        for b in range(self.n_bits):
            lo, hi = int(bit_ptr[b]), int(bit_ptr[b + 1])
            for j, pos in enumerate(range(lo, hi)):
                c = int(bit_to_check_idx[pos])
                bedge[b, j] = edge_of[(c, b)]
        self._bedge_np = bedge

        # ---- megakernel.py:797-804:check -> padded incident BIT indices ----
        cbit = np.where(self._cedge_np >= 0,
                        self._edge_bit_np[np.maximum(self._cedge_np, 0)],
                        -1).astype(np.int32)
        self._cbit_np = cbit
        self._sorted_chk = None

    # ------------------------------------------------------------------ #
    def gamma_for_leg(self, leg_idx):
        """The numpy form of relay_triton.py:426-437 ``_gamma_for_leg``.

        in tridec, leg 0 is ``torch.full((N,), gamma0, dtype=_tdt)``; np.full rounds the same Python float
        to the nearest value in the same dtype, identical bytes."""
        _ndt = np.float64 if self.dtype == "float64" else np.float32
        if leg_idx == 0:
            return np.full((self.n_bits,), self.gamma0, dtype=_ndt)
        rng = np.random.default_rng((self.gamma_seed, leg_idx))
        g = rng.uniform(self.gamma_lo, self.gamma_hi,
                        size=self.n_bits).astype(_ndt)
        return g

    def sorted_checks(self):
        """megakernel.py:657-683 ``_sorted_checks`` line by line."""
        if self._sorted_chk is None:
            deg = self._deg_c_np
            order = np.argsort(deg, kind="stable")          # ascending
            ds = deg[order]
            b = int(self.block)
            nt = (ds.size + b - 1) // b
            degmax = np.array(
                [ds[t * b:(t + 1) * b].max() for t in range(nt)],
                dtype=np.int32)
            cbit = self._cbit_np
            self._sorted_chk = dict(
                order=order.astype(np.int64),
                cedge=self._cedge_np[order],
                deg=ds,
                degmax=degmax,
                cbit=cbit[order],
            )
        return self._sorted_chk

    def mega_arrays(self):
        """The numpy form of megakernel.py:833-857 ``_mega_tensors``, returned in the same order
        (ebit32, cedge_s, cbit_s, deg_s, degmax, order, gamma_all, wllr_dt)."""
        ebit = self._edge_bit_np.astype(np.int32)
        sc = self.sorted_checks()
        n_legs = 1 + self.num_sets
        gamma_all = np.ascontiguousarray(np.stack(
            [self.gamma_for_leg(leg) for leg in range(n_legs)]))   # (n_legs, N)
        wllr_dt = self._wllr_np.astype(
            np.float64 if self.dtype == "float64" else np.float32)
        return (ebit, sc["cedge"], sc["cbit"], sc["deg"], sc["degmax"],
                sc["order"], gamma_all, wllr_dt)
