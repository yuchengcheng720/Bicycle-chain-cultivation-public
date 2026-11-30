# -*- coding: utf-8 -*-
"""Batched history (Q1 mass_committed) lane.

``SamplingNetworkSession.mass_committed`` (mgstate.py:700) replayed for a
whole batch without per-shot Python sessions.  Closed form: with ``k`` from
``elimination.evaluate`` and the static boundary factor ``F2`` over the
committed events,

    mass_committed = entries[0].coefficient
                     * omega(mod8(k.phase + 2*qvalue(shift2, k.linear, k.upper)),
                             k.power)

where ``shift2 = F2.solve(outcomes ^ parity(events & k.base))`` — the
``contract`` over the all-zero kernel columns leaves phase/power untouched
(``column_change`` of zero columns is empty) and ``q.linear/q.upper`` die
inside it.  Every ingredient is batched:

  * session init: rhs -> shift via the precomputed event-support solve
    matrix (``solve_matrix`` prototype); quadratic linear / base / constant
    are fixed GF(2)/Z4 maps of (shift, frame bits, common exponents);
  * the telescoped ``update``: magic phase updates are fixed rows gated by
    per-shot Z4 coefficients (one int matmul);
  * ``elimination.evaluate`` = the batched ``StepSchedule.evaluate``
    (exact for the network layer, same steps);
  * the boundary stage: static factor -> consistency rows + solve matrix;
    ``qvalue`` is a bilinear form (popcount arithmetic, exact integers).

Lanes that would diverge from the reference semantics — odd phase-update
coefficients (upper book-keeping), elimination ``matches`` parity failures —
are returned as fallback indices for the per-shot CPU lane, exactly like the
network layer's per-lane fallback.  ``zero`` sessions, contradictions and
inconsistent boundary systems are deterministic zeros.
"""
from __future__ import annotations

import numpy as np

from .mgbits import Bits, Factor, unit
from .mgalgebra import mod8


def _bits_row(mask: Bits, width: int) -> np.ndarray:
    out = np.zeros(width, np.uint8)
    for j in mask.indices():
        if j < width:
            out[j] = 1
    return out


def _pack_cols(columns, width: int) -> np.ndarray:
    if not len(columns):
        return np.zeros((0, width), np.uint8)
    return np.stack([_bits_row(c, width) for c in columns])


def _parity_bits(rows: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    """GF(2) parity products: rows (n, w), vecs (B, w) -> (B, n)."""
    return (vecs @ rows.T) & 1


def _pack_u64(bits: np.ndarray) -> np.ndarray:
    """(n, w) uint8 bit rows -> (n, ceil(w/64)) packed little-endian uint64."""
    n, w = bits.shape
    bytes_ = np.packbits(bits, axis=1, bitorder="little")
    w64 = (w + 63) // 64
    need = w64 * 8
    if bytes_.shape[1] < need:
        bytes_ = np.concatenate([bytes_, np.zeros((n, need - bytes_.shape[1]), np.uint8)], axis=1)
    return bytes_.view("<u8").reshape(n, w64).astype(np.uint64)


def _parity_packed(rows_u64: np.ndarray, vecs_u64: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Packed popcount parity: (n, w64) rows ^ (B, w64) vecs -> (B, n) bits.

    numpy's uint8 matmul has no BLAS path; the packed AND + bitwise_count is
    an order of magnitude faster at these widths (numpy >= 2.0)."""
    B = vecs_u64.shape[0]
    n = rows_u64.shape[0]
    out = np.zeros((B, n), np.uint8)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        t = vecs_u64[:, None, :] & rows_u64[None, s:e, :]
        out[:, s:e] = (np.bitwise_count(t).sum(axis=2) & 1).astype(np.uint8)
    return out


class HistoryBatch:
    """Precomputed batched mass_committed operator for one schedule."""

    def __init__(self, schedule, device: str = "cuda"):
        import torch  # noqa: F401 (availability trigger; no module reference is kept, so instances stay picklable)

        from .torch_engine import StepSchedule  # noqa: F401

        self.device = device
        prep = schedule.sampling_plan
        if prep.contraction is None or prep.certificate is None:
            raise ValueError("history batch needs the contraction path (unprepared certificate)")
        n = prep.parent.reference
        self.prep = prep

        # ---- session init maps ------------------------------------------------
        sector_w = max([schedule.sector_support.base.size()]
                       + [c.size() for c in schedule.sector_support.columns])
        self.sector_base = _bits_row(schedule.sector_support.base, sector_w)
        self.sector_cols = _pack_cols(schedule.sector_support.columns, sector_w)
        self.sector_cols_p = _pack_u64(self.sector_cols.T)  # (sector_w, coord64)
        self.n_coord = len(schedule.sector_support.columns)
        rhs_dim = max(sector_w, len(n.reference_outcomes))
        ref_out = np.zeros(rhs_dim, np.uint8)
        for j in range(len(n.reference_outcomes)):
            if n.reference_outcomes[j]:
                ref_out[j] = 1
        self.ref_outcomes = ref_out
        self.sector_w = sector_w
        self.rhs_dim = rhs_dim

        f1 = n.event_support.factor
        cols1 = [f1.solve(unit(a)) for a in range(rhs_dim)]
        shift_w = max([c.size() for c in cols1] + [1])
        self.solve1 = _pack_cols(cols1, shift_w)  # (rhs_dim, w_shift)
        self.zeros1 = _pack_cols(f1.zeros, rhs_dim)
        self.shift_w = shift_w
        # packed GF(2) copies of the wide statics (parity via popcount)
        self.zeros1_p = _pack_u64(self.zeros1)          # (n_zero, rhs64)
        self.solve1_cols_p = _pack_u64(self.solve1.T)   # (shift_w, rhs64)

        pulled = prep.contraction.pulled_reference
        self.pulled_linear = np.array(pulled.linear, np.int64)
        q_dim = len(pulled.linear)
        self.q_dim = q_dim
        self.sector_signs = _pack_cols(prep.sector_signs, shift_w)

        traced = n.traced.clifford
        keep = len(n.boundary.keep)
        self.keep_n = keep
        base_rows = np.stack([_bits_row(traced.boundary[j][0], shift_w) for j in range(keep)])
        base_init = np.array(
            [1 if n.restricted.clifford.boundary[j][1] else 0 for j in range(keep)], np.uint8)
        self.base_rows = base_rows
        self.base_init = base_init
        self.keep_rows = _pack_cols(n.boundary.keep, schedule.physical + schedule.magic_slots)
        self.keep_rows_p = _pack_u64(self.keep_rows)
        # qvalue(shift, traced.linear, traced_upper) as GF(2) forms
        tl = np.array(traced.linear[:shift_w], np.int64)
        self.traced_l1 = (tl & 1).astype(np.uint8)
        self.traced_l2 = ((tl >> 1) & 1).astype(np.uint8)
        self.traced_upper = _pack_cols(traced.upper[:shift_w], shift_w).astype(np.uint8)

        self.magic = len(n.magic)
        self.bra_offsets = np.array(n.bra_offsets, np.int64)
        self.ket_offsets = np.array(n.ket_offsets, np.int64)
        self.bra_magic = _pack_cols(n.maps.bra_magic, shift_w)
        self.ket_magic = _pack_cols(n.maps.ket_magic, shift_w)
        self.reference_exponents = np.array(n.reference_exponents, np.int64)
        self.restricted_power = int(n.restricted.clifford.power)
        self.const0 = mod8(int(n.restricted.clifford.constant) + int(n.phase_constant))

        # phase-update rows: (magic j, side, shared-row flag)
        rows: list[np.ndarray] = []
        self.row_info: list[tuple[int, int, bool]] = []
        for j in range(self.magic):
            shared = prep.bra_phase[j] == prep.ket_phase[j]
            rows.append(_bits_row(prep.bra_phase[j], q_dim))
            self.row_info.append((j, 0, shared))
            if not shared:
                rows.append(_bits_row(prep.ket_phase[j], q_dim))
                self.row_info.append((j, 1, False))
        self.phase_rows = (_pack_cols(rows, q_dim) if False else
                           (np.stack(rows) if rows else np.zeros((0, q_dim), np.uint8))).astype(np.int64)
        self.n_rows = len(rows)
        self.plan_magic = np.array(schedule.plan_magic, np.int64)
        # per phase-row upper mutation masks (phase_add_even's `upper[j].xor_above(a, j)`
        # for odd c): MUT[r] as packed (q_dim, words) — the net per-shot mutation is
        # the XOR of the masks for rows with odd c (matches() requires the net to
        # cancel back to the pulled reference upper)
        wq = (q_dim + 63) // 64 or 1
        self.wq = wq
        self.upper_words = max((u.w.size for u in pulled.upper), default=0)
        wu = max(self.upper_words, wq)
        self.wu = wu
        pulled_packed = np.zeros((q_dim, wu), np.uint64)
        for j, u in enumerate(pulled.upper):
            for wi in range(min(wu, u.w.size)):
                pulled_packed[j, wi] = np.uint64(int(u.w[wi]))
        self.pulled_upper_packed = pulled_packed
        # per phase-row upper mutation masks (phase_add_even's
        # `upper[j].xor_above(a, j)` for odd c): the net per-shot mutation is
        # the XOR of masks for rows with odd c; matches() requires it to cancel
        row_bits = []
        for j in range(self.magic):
            shared = prep.bra_phase[j] == prep.ket_phase[j]
            row_bits.append(prep.bra_phase[j])
            if not shared:
                row_bits.append(prep.ket_phase[j])
        assert len(row_bits) == self.n_rows
        mut = np.zeros((max(self.n_rows, 1), q_dim, wu), np.uint64)
        for r, a in enumerate(row_bits):
            for j in a.indices():
                if j + 1 < a.size():
                    above = a.above(j)
                    for wi in range(min(wu, above.w.size)):
                        mut[r, j, wi] ^= np.uint64(int(above.w[wi]))
        self.mut_masks = mut[: self.n_rows] if self.n_rows else np.zeros((0, q_dim, wu), np.uint64)

        # elimination steps + per-shot parity gate
        el = prep.contraction.clifford
        self.elimination = StepSchedule(el, q_dim, device)
        self.el_parity = np.array(el.parity, np.int64)
        if [Bits(u) for u in pulled.upper] != [Bits(u) for u in el.input_upper]:
            # pulled reference upper must equal the contraction input at rest
            raise ValueError("pulled reference upper != elimination input upper")
        self._rebuilt_cache: dict = {}

        # ---- boundary factor (static) ----------------------------------------
        # forms[i] = mask of columns containing bit i (mgbits.transpose)
        from .mgbits import transpose as _transpose

        self._forms = _transpose(list(el.columns), keep)
        events = None  # filled on first evaluate (gd static events)
        self._events_set = False

        # coefficient
        entries = prep.certificate.reference.entries
        self.coeff = entries[0].coefficient if entries else None

    # ------------------------------------------------------------------ setup
    def _ensure_events(self, gd):
        if self._events_set:
            return
        events = list(gd.static_boundary_events)
        self._events_cache = events
        el = self.prep.contraction.clifford
        self.static_ops = self._boundary_ops(el.columns, el.upper, events)
        self._events_set = True

    # ------------------------------------------------------------------ forward

    def evaluate(self, gd, dout, frame_x_bits, common, coords):
        """(scalars, fallback_idx).  frame_x_bits (B, width), common (B, magic),
        coords (B, n_coord) uint8 sector-coordinate bits."""
        import torch

        from .mgscalar import Scalar
        from .torch_engine import StepSchedule  # noqa: F401

        self._ensure_events(gd)
        B = frame_x_bits.shape[0]
        dev = self.device

        # -- session init -------------------------------------------------------
        sector = _parity_packed(self.sector_cols_p, _pack_u64(coords))
        sector ^= self.sector_base[None, :]
        rhs = np.zeros((B, self.rhs_dim), np.uint8)
        w = min(sector.shape[1], self.rhs_dim)
        rhs[:, :w] = sector[:, :w]
        rhs ^= self.ref_outcomes[None, :]
        rhs_p = _pack_u64(rhs)
        zero_session = _parity_packed(self.zeros1_p, rhs_p).any(axis=1)
        shift = _parity_packed(self.solve1_cols_p, rhs_p).astype(np.uint8)

        lin = (self.pulled_linear[None, :] + 2 * _parity_bits(self.sector_signs, shift)) % 4
        base = _parity_bits(self.base_rows, shift) ^ self.base_init[None, :]

        bra_after = _parity_bits(self.bra_magic, shift) ^ (self.bra_offsets != 0)[None, :]
        ket_after = _parity_bits(self.ket_magic, shift) ^ (self.ket_offsets != 0)[None, :]
        bra_i = bra_after.astype(np.int64)
        ket_i = ket_after.astype(np.int64)
        bo = (self.bra_offsets != 0).astype(np.int64)[None, :]
        ko = (self.ket_offsets != 0).astype(np.int64)[None, :]

        def sgn(x):
            return np.where(x != 0, -1, 1)

        re = self.reference_exponents[None, :]
        v_bra = (-re * (sgn(bra_i) - sgn(bo))) % 8
        v_ket = (re * (sgn(ket_i) - sgn(ko))) % 8
        const = np.full(B, self.const0, np.int64)
        const = (const + (re * (ket_i - ko - bra_i + bo)).sum(axis=1)) % 8

        s1 = shift
        part_lin = ((s1 & self.traced_l1).sum(axis=1, dtype=np.int64)
                    + 2 * (s1 & self.traced_l2).sum(axis=1, dtype=np.int64)) % 4
        vm = (s1 @ self.traced_upper.T) & 1 if self.traced_upper.size else np.zeros((B, self.shift_w), np.uint8)
        part_quad = ((vm & s1[:, : vm.shape[1]]).sum(axis=1, dtype=np.int64)) % 2 if vm.shape[1] else np.zeros(B, np.int64)
        const = (const + 2 * ((part_lin + 2 * part_quad) % 4)) % 8

        delta = (common.astype(np.int64) % 8 - self.plan_magic[None, :]) % 8
        v_bra_u = (-delta * sgn(bra_i)) % 8
        v_ket_u = (delta * sgn(ket_i)) % 8
        const = (const + (delta * (ket_i - bra_i)).sum(axis=1)) % 8

        cb = np.concatenate([(v_bra // 2) % 4, (v_bra_u // 2) % 4], axis=1)
        ck = np.concatenate([(v_ket // 2) % 4, (v_ket_u // 2) % 4], axis=1)
        value_odd = (((v_bra | v_ket | v_bra_u | v_ket_u) & 1) != 0).any(axis=1)
        c_init = np.zeros((B, self.n_rows), np.int64)
        c_upd = np.zeros((B, self.n_rows), np.int64)
        for r, (j, side, shared) in enumerate(self.row_info):
            if side == 0:
                if shared:
                    c_init[:, r] = (cb[:, j] + ck[:, j]) % 4
                    c_upd[:, r] = (cb[:, self.magic + j] + ck[:, self.magic + j]) % 4
                else:
                    c_init[:, r] = cb[:, j]
                    c_upd[:, r] = cb[:, self.magic + j]
            else:
                c_init[:, r] = ck[:, j]
                c_upd[:, r] = ck[:, self.magic + j]
        c_all = (c_init + c_upd) % 4
        odd_bits = ((c_init & 1) != 0) ^ ((c_upd & 1) != 0)
        net_mut = np.zeros((B, self.q_dim, self.wu), np.uint64)
        if self.n_rows:
            for r in range(self.n_rows):
                if odd_bits[:, r].any():
                    sel = odd_bits[:, r].astype(bool)
                    net_mut[sel] ^= self.mut_masks[r][None, :, :]
        upper_eq = (net_mut == 0).all(axis=(1, 2))
        lin = (lin + c_all @ self.phase_rows) % 4

        base = base ^ _parity_packed(self.keep_rows_p, _pack_u64(frame_x_bits.astype(np.uint8)))
        parity_ok = ((lin & 1) == self.el_parity[None, :]).all(axis=1)

        # -- classification & groups --------------------------------------------
        contradictions = dout["contradictions"].astype(bool)
        hard_zero = zero_session | contradictions
        match_ok = upper_eq & parity_ok & (~value_odd)
        idx_static = np.nonzero(match_ok & (~hard_zero))[0]
        idx_rebuild = np.nonzero((~match_ok) & (~hard_zero))[0]

        groups = [(idx_static, self.elimination, self.static_ops)]
        cpu_fallback: list[int] = []
        handled: list[int] = []
        if len(idx_rebuild):
            keys: dict = {}
            for b in idx_rebuild.tolist():
                key = ((lin[b] & 1).tobytes(), net_mut[b].tobytes())
                keys.setdefault(key, []).append(b)
            for key, lanes in keys.items():
                got = self._rebuilt(lin[lanes[0]], net_mut[lanes[0]])
                if got is None:
                    cpu_fallback.extend(lanes)
                    continue
                groups.append((np.asarray(lanes, np.int64), got[0], got[1]))

        outcomes = dout["outcomes_all"]
        scalars: list = [None] * B
        for idx, sched, ops in groups:
            if not len(idx):
                continue
            idx = np.asarray(idx, np.int64)
            t_lin = torch.from_numpy(lin[idx].astype(np.int64)).to(device=dev)
            t_pow = torch.full((len(idx),), self.restricted_power, dtype=torch.int64, device=dev)
            t_const = torch.from_numpy(const[idx]).to(device=dev)
            wbase = (self.keep_n + 63) // 64 or 1
            by = np.packbits(base[idx], axis=1, bitorder="little")
            need = wbase * 8
            if by.shape[1] < need:
                by = np.concatenate([by, np.zeros((by.shape[0], need - by.shape[1]), np.uint8)], axis=1)
            t_base = torch.from_numpy(by.view("<u8").astype(np.int64)).to(device=dev)
            zk, bo, po, ph, kl = sched.evaluate(t_base, t_lin, t_pow, t_const)
            zk = zk.cpu().numpy()
            po = po.cpu().numpy()
            ph = ph.cpu().numpy()
            kl = kl.cpu().numpy()
            words = bo.cpu().numpy().astype(np.uint64).view(np.uint8).reshape(len(idx), wbase * 8)
            bb = np.unpackbits(words, axis=1, bitorder="little")[:, : self.keep_n]
            coeffs, powers, inconsistent = self._group_scalars(
                idx, kl, po, ph, bb, outcomes, ops)
            for t, b in enumerate(idx.tolist()):
                handled.append(b)
                if hard_zero[b] or zk[t] or inconsistent[t]:
                    scalars[b] = Scalar((0, 0, 0, 0), 0)
                else:
                    scalars[b] = Scalar(tuple(int(v) for v in coeffs[t]), int(powers[t]))
        for b in np.nonzero(hard_zero)[0].tolist():
            scalars[b] = Scalar((0, 0, 0, 0), 0)
        return scalars, cpu_fallback

    def _boundary_ops(self, columns, upper_rows, events):
        """Static boundary-factor operator for one elimination structure."""
        from .mgbits import xors as _xors, transpose as _transpose

        forms = _transpose(list(columns), self.keep_n)
        equations = [_xors(forms, row) for row in events]
        f2 = Factor(equations, len(columns))
        cols2 = [f2.solve(unit(a)) for a in range(len(events))]
        shift2_w = max([c.size() for c in cols2] + [1])
        solve2 = _pack_cols(cols2, shift2_w)
        zeros2 = _pack_cols(f2.zeros, len(events))
        events_m = _pack_cols(events, self.keep_n)
        upper_w = max([u.size() for u in upper_rows] + [1])
        k_upper = _pack_cols(upper_rows, upper_w).astype(np.uint8)
        return {"solve2": solve2, "zeros2": zeros2, "events": events_m,
                "n_cols": len(columns), "k_upper": k_upper, "shift2_w": shift2_w}

    def _group_scalars(self, idx, l, power, phase, base_bits, outcomes, ops):
        """Closed-form boundary stage for one group: returns (values, zero_mask)."""
        import torch

        from .torch_engine import _omega_batch, _scalar_mul_batch, scalar_to_tensors

        idx = np.asarray(idx, np.int64)
        n = len(idx)
        rhs2 = (outcomes[idx].astype(np.uint8) ^ _parity_bits(ops["events"], base_bits)) & 1
        inconsistent = _parity_bits(ops["zeros2"], rhs2).any(axis=1)
        shift2 = (rhs2 @ ops["solve2"]) & 1
        lc = l % 4
        l1 = (lc & 1).astype(np.uint8)
        l2 = ((lc >> 1) & 1).astype(np.uint8)
        n_cols = ops["n_cols"]
        s2c = shift2[:, :n_cols] if shift2.shape[1] >= n_cols else np.pad(
            shift2, ((0, 0), (0, n_cols - shift2.shape[1])))
        a_lin = ((s2c & l1).sum(axis=1, dtype=np.int64) + 2 * (s2c & l2).sum(axis=1, dtype=np.int64)) % 4
        uw = ops["k_upper"].shape[1]
        s2u = shift2[:, :uw] if shift2.shape[1] >= uw else np.pad(shift2, ((0, 0), (0, uw - shift2.shape[1])))
        vm2 = (s2u @ ops["k_upper"].T) & 1 if ops["k_upper"].size else np.zeros((n, 0), np.uint8)
        a_quad = ((vm2 & s2c[:, :vm2.shape[1]]).sum(axis=1, dtype=np.int64) % 2) if vm2.shape[1] else 0
        q_const = (a_lin + 2 * a_quad) % 4
        phase2 = (phase + 2 * q_const) % 8
        t_phase2 = torch.from_numpy(phase2).to(device=self.device)
        t_pow = torch.from_numpy(power).to(device=self.device)
        coeffs, powers = _omega_batch(t_phase2, t_pow)
        if self.coeff is not None and not (self.coeff.c == (0, 0, 0, 0) and self.coeff.power == 0):
            cc, cp = scalar_to_tensors(self.coeff, n, self.device)
            coeffs, powers = _scalar_mul_batch(cc, cp, coeffs, powers)
        return coeffs.cpu().numpy(), powers.cpu().numpy(), inconsistent

    # ------------------------------------------------------------------ rebuilds
    def _rebuilt(self, lin_rep, net_rep):
        """(StepSchedule, boundary_ops) for one distinct matches()-failing
        structure, mirroring weighted()'s CliffordContraction(columns, q);
        None when the structure cannot be batched."""
        key = ((lin_rep & 1).tobytes(), net_rep.tobytes())
        if key in self._rebuilt_cache:
            return self._rebuilt_cache[key]
        from .mgcontraction import CliffordContraction
        from .mgalgebra import Quadratic
        from .torch_engine import StepSchedule

        upper_bits = []
        upper = self.pulled_upper_packed ^ net_rep.astype(np.uint64)
        for j in range(self.q_dim):
            v = 0
            for w in reversed(range(self.wu)):
                v = (v << 64) | (int(upper[j, w]) & 0xFFFFFFFFFFFFFFFF)
            upper_bits.append(Bits(v))
        quad = Quadratic(0, [int(x) for x in lin_rep], upper_bits)
        try:
            cliff = CliffordContraction(self.prep.contraction.columns, quad)
            sched = StepSchedule(cliff, self.q_dim, self.device)
            ops = self._boundary_ops(cliff.columns, cliff.upper, self._events_cache)
        except Exception:  # noqa: BLE001 — unbatchable structure goes CPU
            self._rebuilt_cache[key] = None
            return None
        out = (sched, ops)
        self._rebuilt_cache[key] = out
        return out
