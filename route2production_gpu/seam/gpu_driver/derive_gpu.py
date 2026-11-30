# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Reimplementation in NumPy (operator synthesis for the GPU derive) of logic of magna
# (https://github.com/itpyi/magna, commit 5684747, MPL-2.0), from the files under
# core/magna/native/:
#   compile/plan.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""S1 -> derived-state GPU derive: fixed GF(2) operator synthesis + batched matmul.

The per-shot derived state consumed by the 12 batched query networks is an
affine GF(2) function of the S1 snapshot bits (the
echelon insertion structure is value-independent — mgexperiment
moment_events_static):

  frame.x/z = feedback ⊕ (XOR of the selected noise actions' static suffix
              frames) ⊕ (protocol frames of the set controller decisions);
  known.values / observed / committed outcomes / caps / contradictions rows
            = affine over [word bits | noise-frame x bits | sector coords |
              decision bits].

``GpuDerive`` builds once per schedule:
  * a packed per-noise-action frame-contribution table (the ``fault_frame``
    suffix walk resolved up front for every action);
  * the linear-form matrix ``M`` via one symbolic replay of
    ``mgexperiment.derive_state`` whose values track formal GF(2) sums;
  * continuation matrices for the target-stage frames.

``derive_batch`` evaluates the operators for a batch (gather-XOR for the
sparse noise selection, fp32 matmuls mod 2 for the affine outputs, numpy
unpackbits for the packed tables).  Semantics follow the CPU
``derive_state``/``replay_shot`` reference (``mgexperiment.py``).
"""
from __future__ import annotations

import numpy as np

from .mgbits import Bits
from .mgstate import Frame


# ------------------------------------------------------------------------------
# GF(2) forms over K basis vars + one constant bit (packed uint64)
# ------------------------------------------------------------------------------
class FormSpace:
    def __init__(self, n_vars: int):
        self.n_vars = n_vars
        self.const_bit = n_vars
        self.kw = (n_vars + 1 + 63) // 64

    def zero(self) -> np.ndarray:
        return np.zeros(self.kw, np.uint64)

    def var(self, i: int) -> np.ndarray:
        w = np.zeros(self.kw, np.uint64)
        w[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        return w

    def const(self, bit) -> np.ndarray:
        if isinstance(bit, Bits):
            return self._pack_bits(bit)
        if not bit:
            return np.zeros(self.kw, np.uint64)
        w = np.zeros(self.kw, np.uint64)
        w[self.const_bit >> 6] |= np.uint64(1) << np.uint64(self.const_bit & 63)
        return w

    def _pack_bits(self, bits: Bits) -> np.ndarray:
        w = np.zeros(self.kw, np.uint64)
        data = np.unpackbits(bits.w.astype("<u8").view(np.uint8), bitorder="little") if bits.w.size else np.zeros(0, np.uint8)
        for i in np.nonzero(data)[0]:
            if i < self.n_vars or i == self.const_bit:
                w[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        # constants beyond n_vars collapse onto the const bit
        extra = np.nonzero(data[self.n_vars:])[0]
        if len(extra):
            w[self.const_bit >> 6] |= np.uint64(1) << np.uint64(self.const_bit & 63)
        return w

    def eval_bit(self, form: np.ndarray, bits: np.ndarray) -> int:
        """Evaluate one form against per-lane basis bits (bits includes const)."""
        v = np.bitwise_and(form[None, :], bits)
        packed = np.bitwise_xor.reduce(v, axis=1)
        return int(packed & 1)

    def eval_matrix(self, forms: np.ndarray, lanes: np.ndarray) -> np.ndarray:
        """(n, kw) forms ^ (B, kw) lanes -> (B, n) bit values."""
        v = lanes[:, None, :] & forms[None, :, :]
        packed = np.bitwise_xor.reduce(v, axis=2)
        return (packed & 1).astype(np.uint8)


def row_xor_forms(row: Bits, forms, space: FormSpace) -> np.ndarray:
    out = np.zeros(space.kw, np.uint64)
    for i in row.indices():
        if i < len(forms):
            out ^= forms[i]
    return out


# ------------------------------------------------------------------------------
# symbolic echelon mirrors (structure static; values are forms)
# ------------------------------------------------------------------------------
class SymKnowledge:
    def __init__(self, space: FormSpace):
        self.space = space
        self.rows: list[Bits] = []
        self.values: list[np.ndarray] = []
        self.pivots: list[int] = []
        self.basis: list[tuple[Bits, np.ndarray]] = []

    def reduce(self, mask: Bits, form: np.ndarray):
        w = [int(v) for v in mask.w]
        while w:
            pivot = 64 * (len(w) - 1) + (w[-1].bit_length() - 1)
            if pivot >= len(self.pivots) or self.pivots[pivot] < 0:
                break
            row, value = self.basis[self.pivots[pivot]]
            n = max(len(w), row.w.size)
            if len(w) < n:
                w = w + [0] * (n - len(w))
            for i in range(row.w.size):
                w[i] ^= int(row.w[i])
            form = form ^ value
            while w and not w[-1]:
                w.pop()
        return Bits(np.array(w, dtype=np.uint64)), form

    def insert(self, mask: Bits, form: np.ndarray):
        residual, value = self.reduce(mask, form)
        if residual.empty():
            return False
        pivot = residual.size() - 1
        if pivot >= len(self.pivots):
            self.pivots.extend([-1] * (pivot + 1 - len(self.pivots)))
        self.pivots[pivot] = len(self.basis)
        self.basis.append((residual, value))
        return True

    def request(self, expressions):
        pending: list[Bits] = []
        outputs = []
        for mask, form in expressions:
            residual, known = self.reduce(mask, np.zeros(self.space.kw, np.uint64))
            if residual.empty():
                outputs.append((None, form ^ known))
                continue
            index = None
            for j, p in enumerate(pending):
                if p == residual:
                    index = j
                    break
            if index is None:
                index = len(pending)
                pending.append(residual)
            outputs.append((index, form ^ known))
        return pending, outputs

    def observe(self, pending, outputs, word_forms):
        for j in range(len(pending)):
            if self.insert(pending[j], word_forms[j]):
                self.rows.append(pending[j])
                self.values.append(word_forms[j])
        zero = np.zeros(self.space.kw, np.uint64)
        return [form ^ (word_forms[index] if index is not None else zero)
                for index, form in outputs]


class SymCommitted:
    """ReferenceHistoryBoundary mirror: static rows, symbolic outcome forms."""

    def __init__(self, parent, space: FormSpace, sector_forms):
        self.space = space
        self.parent = parent
        n_closed = len(parent.closed)
        self.n_closed = n_closed
        # sector.low(n_closed): zero-padded beyond the sector coordinate width.
        # COPY: multiple layers (main + alt world) share the sector forms and
        # synchronize folds mutate actual_closed entries in place
        zero = np.zeros(space.kw, np.uint64)
        self.actual_closed = [sector_forms[j].copy() if j < len(sector_forms) else zero.copy()
                              for j in range(n_closed)]
        self.previous_x: list[np.ndarray] = []
        self.boundary_events: list[Bits] = []
        self.boundary_outcomes: list[np.ndarray] = []
        self.rhs: list[np.ndarray] = []
        self.closed_parts: list[Bits] = []
        self.pivots: list[int] = []
        self.open_slots: list[int] = []
        self.contradiction_rows: list[int] = []
        self.closed_incidence: list[list[int]] = [[] for _ in range(n_closed)]
        self.physical_incidence: list[list[int]] = [[] for _ in range(len(parent.closed_images))]

    def synchronize(self, frame_x_forms):
        # Bits shrink when XOR clears trailing bits: the delta must span the
        # union of the new frame and previous_x (real semantics — frame.x ^
        # previous_x over full Bits), never the narrower of the two lists
        width = len(frame_x_forms)
        total = max(width, len(self.previous_x))
        zero = np.zeros(self.space.kw, np.uint64)
        if len(self.previous_x) < total:
            self.previous_x += [zero.copy() for _ in range(total - len(self.previous_x))]
        forms = list(frame_x_forms) + [zero.copy() for _ in range(total - width)]
        delta = [forms[j] ^ self.previous_x[j] for j in range(total)]
        # xor_rows_prefix semantics (mgstate.py:446): closed_images is indexed
        # by FRAME BIT j; entry j is the mask of closed positions it toggles.
        # Symbolically: closed position i accumulates delta_j for every j with
        # bit i set in closed_images[j] (constant gate, still linear).
        limit = min(total, len(self.parent.closed_images))
        closed_delta = [np.zeros(self.space.kw, np.uint64) for _ in range(self.n_closed)]
        for j in range(limit):
            d = delta[j]
            if not d.any():
                continue
            for i in self.parent.closed_images[j].indices():
                if i < self.n_closed:
                    closed_delta[i] ^= d
        for j in range(self.n_closed):
            self.actual_closed[j] ^= closed_delta[j]
        for bit in range(self.n_closed):
            d = closed_delta[bit]
            for index in self.closed_incidence[bit]:
                self._toggle(index, d)
        for bit in range(min(total, len(self.physical_incidence))):
            d = delta[bit]
            for index in self.physical_incidence[bit]:
                self._toggle(index, d)
        self.previous_x = forms

    def _toggle(self, index: int, form: np.ndarray):
        slot = self.open_slots[index]
        if slot < 0:
            self.rhs[index] ^= form
        else:
            self.boundary_outcomes[slot] ^= form

    def append(self, coordinates: Bits, value: np.ndarray, physical: Bits | None):
        row = coordinates.rshift(self.n_closed)
        direct = row.empty() and physical is not None
        # value folds actual_closed (parity_and, mgstate.py:473); `closed` stays
        # the RAW low coordinates (mgstate.py:475) — closed_parts and the
        # closed-incidence live on raw bits, never folded.
        value = value ^ row_xor_forms(coordinates.low(self.n_closed), self.actual_closed, self.space)
        closed = Bits(0) if direct else coordinates.low(self.n_closed)
        while not row.empty():
            pivot = row.size() - 1
            if pivot >= len(self.pivots) or self.pivots[pivot] < 0:
                break
            slot = self.pivots[pivot]
            row ^= self.boundary_events[slot]
            closed ^= self.closed_parts[slot]
            value ^= self.boundary_outcomes[slot]
        index = len(self.rhs)
        self.rhs.append(value)
        if row.empty():
            self.open_slots.append(-1)
            self.contradiction_rows.append(index)
        else:
            pivot = row.size() - 1
            if pivot >= len(self.pivots):
                self.pivots.extend([-1] * (pivot + 1 - len(self.pivots)))
            slot = len(self.boundary_events)
            self.pivots[pivot] = slot
            self.open_slots.append(slot)
            self.boundary_events.append(row)
            self.boundary_outcomes.append(value)
            self.closed_parts.append(closed)
        if direct:
            for bit in physical.indices():
                if bit < len(self.physical_incidence):
                    self.physical_incidence[bit].append(index)
        else:
            for bit in closed.indices():
                if bit < len(self.closed_incidence):
                    self.closed_incidence[bit].append(index)

    def value(self, coordinates: Bits) -> np.ndarray:
        out = row_xor_forms(coordinates.low(self.n_closed), self.actual_closed, self.space)
        row = coordinates.rshift(self.n_closed)
        while not row.empty():
            pivot = row.size() - 1
            slot = self.pivots[pivot]
            row ^= self.boundary_events[slot]
            out ^= self.boundary_outcomes[slot]
        return out


# ------------------------------------------------------------------------------
# per-action noise frame table (fault_frame resolved up front, vectorized)
# ------------------------------------------------------------------------------
class NoiseFrames:
    def __init__(self, schedule, width: int):
        transport = schedule.transport
        n_actions = len(schedule.noise_actions)
        words = (width + 63) // 64
        self.width = width
        self.words = words
        x_tab = np.zeros((n_actions + 1, words), np.uint64)  # row n_actions = zero pad
        z_tab = np.zeros((n_actions + 1, words), np.uint64)

        by_name = {name: transport.locations[name] for name in transport.locations}
        # per history wire: sorted ops + successors; per successor wire: the
        # suffix table (the real fault_frame indexes transport.suffix by the
        # history successor, NOT by the fault wire — plan.hpp fault_frame)
        hist_arrays: dict[int, tuple[np.ndarray, list[int]]] = {}
        for wire, entries in transport.histories.items():
            ops = np.array([op for op, _ in entries], np.int64)
            succ = [s for _, s in entries]
            hist_arrays[wire] = (ops, succ)
        suffix_arrays: dict[int, tuple[np.ndarray, list]] = {}

        def suffix_of(succ_wire):
            if succ_wire not in suffix_arrays:
                suffix = transport.suffix.get(succ_wire)
                if suffix is None:
                    suffix_arrays[succ_wire] = None
                else:
                    suffix_arrays[succ_wire] = (
                        np.array([e.position for e in suffix], np.int64), suffix)
            return suffix_arrays[succ_wire]

        for a, action in enumerate(schedule.noise_actions):
            faults: list[tuple[object, int, int]] = []
            if action.report:
                anchor, wire = schedule.report_anchors[action.report]
                faults.append((by_name[anchor], wire, 1))
            else:
                for pauli, wire in action.gates:
                    faults.append((by_name[action.anchor], wire, pauli))
            for loc, wire, pauli in faults:
                ha = hist_arrays.get(wire)
                if ha is None:
                    continue
                ops, succ = ha
                h = int(np.searchsorted(ops, loc.index, side="right")) - 1
                if h < 0 or succ[h] < 0:
                    continue
                sp = suffix_of(succ[h])
                if sp is None:
                    continue
                positions, suffix = sp
                entry_idx = int(np.searchsorted(positions, loc.position, side="left"))
                if entry_idx >= len(positions):
                    continue
                e = suffix[entry_idx]
                if pauli == 1 or pauli == 3:
                    _pack_into(e.x.x, x_tab[a])
                    _pack_into(e.x.z, z_tab[a])
                if pauli == 2 or pauli == 3:
                    _pack_into(e.z.x, x_tab[a])
                    _pack_into(e.z.z, z_tab[a])
        self.x_tab = x_tab
        self.z_tab = z_tab

    def batch_frames(self, selected_lists, feedback: Frame, protocol_by_decision: list[Frame],
                     decisions_lists):
        """(x, z, nx, nz): (B, width) uint8 X/Z bit matrices for a batch, plus
        the PURE-NOISE part nx/nz (selected actions only — no feedback, no
        protocol).  The symbolic frame forms gate the noise contribution with
        nvar lanes, so those lanes must carry the noise bits alone: the final
        frame would smuggle the protocol into the round-0 sync delta (whose
        form has no protocol fold to cancel it).

        ``protocol_by_decision[t]`` is the protocol frame of decision slot t
        (callback.outputs[t] — the sequential snapshot order), NOT frame t."""
        B = len(selected_lists)
        kmax = max((len(s) for s in selected_lists), default=0)
        idx = np.full((B, max(kmax, 1)), self.x_tab.shape[0] - 1, np.int64)
        for b, sel in enumerate(selected_lists):
            if sel:
                idx[b, : len(sel)] = sel
        xw = np.bitwise_xor.reduce(self.x_tab[idx], axis=1) if kmax else np.zeros((B, self.words), np.uint64)
        zw = np.bitwise_xor.reduce(self.z_tab[idx], axis=1) if kmax else np.zeros((B, self.words), np.uint64)
        nx = _unpack_words(xw, self.width)
        nz = _unpack_words(zw, self.width)
        fx = _unpack(feedback.x, self.width)
        fz = _unpack(feedback.z, self.width)
        x = nx ^ fx
        z = nz ^ fz
        for b, dec in enumerate(decisions_lists):
            for k, bit in enumerate(dec):
                if bit and k < len(protocol_by_decision):
                    pf = protocol_by_decision[k]
                    x[b] ^= _unpack(pf.x, self.width)
                    z[b] ^= _unpack(pf.z, self.width)
        return x, z, nx, nz


def _pack_into(bits: Bits, row: np.ndarray):
    w = bits.w
    n = min(len(w), row.shape[0])
    row[:n] ^= w[:n]


def _unpack(bits: Bits, width: int) -> np.ndarray:
    data = np.unpackbits(bits.w.astype("<u8").view(np.uint8), bitorder="little") if bits.w.size else np.zeros(0, np.uint8)
    out = np.zeros(width, np.uint8)
    n = min(len(data), width)
    out[:n] = data[:n]
    return out


def _unpack_words(words: np.ndarray, width: int) -> np.ndarray:
    """Packed uint64 rows (possibly (B, words)) -> LSB-first bits [:, :width]."""
    if words.ndim == 1:
        data = np.unpackbits(words.astype("<u8").view(np.uint8), bitorder="little")
        out = np.zeros(width, np.uint8)
        n = min(len(data), width)
        out[:n] = data[:n]
        return out
    data = np.unpackbits(words.astype("<u8").view(np.uint8), axis=1, bitorder="little")
    out = np.zeros((words.shape[0], width), np.uint8)
    n = min(data.shape[1], width)
    out[:, :n] = data[:, :n]
    return out


# ------------------------------------------------------------------------------
# the synthesized derive
# ------------------------------------------------------------------------------
class GpuDerive:
    """Fixed operators for the S1 -> derived-state linear layer of one schedule.

    One symbolic replay of ``mgexperiment.derive_state`` (values as GF(2) forms
    over [word bits | noise-frame x bits | sector coords | decision bits])
    yields the output matrix ``M``; the noise-action frame table and the
    continuation matrices complete the per-batch evaluation.
    """

    def __init__(self, schedule, build_alt: bool = True):
        from .mgstate import CausalKnowledge
        from .mgbits import unit

        self.schedule = schedule
        self.physical = schedule.physical
        self.magic_slots = schedule.magic_slots
        self.width = schedule.physical + schedule.magic_slots
        # ---- static round structure (echelon insertion is value-independent;
        # mgexperiment.moment_events_static) --------------------------------
        widths = []
        expr_counts = []
        known0 = CausalKnowledge()
        for callback in schedule.callbacks:
            expressions = [(inp.records, 0) for inp in callback.inputs]
            req = known0.request(expressions)
            known0.observe(req, Bits(0))
            widths.append(len(req.pending))
            expr_counts.append(len(expressions))
        expressions = [(unit(r), 0) for r in schedule.sample_records]
        req = known0.request(expressions)
        known0.observe(req, Bits(0))
        widths.append(len(req.pending))
        expr_counts.append(len(expressions))

        sector_dim = len(schedule.sector_support.columns)
        n_dec = sum(len(c.outputs) for c in schedule.callbacks)
        Wd = int(sum(widths))
        K = Wd + self.width + sector_dim + n_dec
        space = FormSpace(K)
        self.space = space
        self.Wd = Wd
        self.round_widths = widths
        self.expr_counts = expr_counts
        self.sector_dim = sector_dim
        self.n_dec = n_dec
        zero = space.zero()
        woff = [int(sum(widths[:r])) for r in range(len(widths))]

        def wvar(round_idx, t):
            return space.var(woff[round_idx] + t)

        def nvar(j):
            return space.var(Wd + j)

        def svar(i):
            return space.var(Wd + self.width + i)

        def dvar(i):
            return space.var(Wd + self.width + sector_dim + i)

        feedback = schedule.transport.feedback_constant
        frame_x = [space.const(feedback.x.bit(j)) ^ nvar(j) for j in range(self.width)]
        base = schedule.sector_support.base
        cols = schedule.sector_support.columns
        # sector_dim counts the COORDINATE bits (the svar lanes); the sector
        # itself is a mask over its own width (base/column sizes), not 71 wide
        sector_width = max(
            [base.size()] + [c.size() for c in cols] + [len(schedule.sampling.closed)]
        )
        self.sector_width = sector_width
        sector_forms = []
        for j in range(sector_width):
            f = space.const(base.bit(j))
            for i in range(sector_dim):
                if cols[i].bit(j):
                    f = f ^ svar(i)
            sector_forms.append(f)

        known = SymKnowledge(space)
        committed = SymCommitted(schedule.sampling, space, sector_forms)
        # world-B mirror: when the round-0 frame evaluates EMPTY for a shot the
        # real synchronize early-outs without updating previous_x, so the
        # sample-round sync folds the ACCUMULATED delta (protocol frames)
        # instead of no-op'ing (mgstate.py previous_x = frame.x aliases the
        # in-place-mutated Bits).  The alt layer skips the round-0 sync and
        # folds once at the sample round; per-shot selection happens in
        # derive_batch (g = [round-0 frame empty]).
        alt = SymCommitted(schedule.sampling, space, sector_forms) if build_alt else None
        dec_values = [zero] * len(schedule.decision_order)
        observed_forms: list[list[np.ndarray]] = []
        dec_counter = 0

        def round_flow(round_idx, expressions, word_forms):
            pending, outputs = known.request(expressions)
            rows = schedule.sampling_records(pending)
            committed.synchronize(frame_x)
            if alt is not None and round_idx == len(widths) - 1:
                alt.synchronize(frame_x)
            n_before = len(known.rows)
            observed = known.observe(pending, outputs, word_forms)
            next_index = n_before
            for j in range(len(pending)):
                if next_index >= len(known.rows):
                    break
                if pending[j] == known.rows[next_index]:
                    physical = None
                    if rows[j].size() <= len(committed.parent.closed):
                        physical = Bits(0)
                        for bit in pending[j].indices():
                            physical.set(schedule.sampling_records.physical[bit])
                    committed.append(rows[j], known.values[next_index], physical)
                    if alt is not None:
                        alt.append(rows[j], known.values[next_index], physical)
                    next_index += 1
            return pending, rows, observed

        # affine fast-path branches are structural: record which rounds would
        # run session.update (the CPU history lane must replay them)
        self.update_rounds: list[int] = []
        for ci, callback in enumerate(schedule.callbacks):
            expressions = []
            for inp in callback.inputs:
                f = space.const(inp.constant)
                for d in inp.decisions:
                    f = f ^ dec_values[d]
                expressions.append((inp.records, f))
            pending, outputs = known.request(expressions)
            rows = schedule.sampling_records(pending)
            if pending and schedule.sampling_records.affine_values(
                    pending, rows, len(schedule.sampling.closed), Frame(), Bits(0)) is None:
                self.update_rounds.append(ci)
            committed.synchronize(frame_x)
            word_forms = [wvar(ci, t) for t in range(len(pending))]
            n_before = len(known.rows)
            observed = known.observe(pending, outputs, word_forms)
            observed_forms.append(observed)
            next_index = n_before
            for j in range(len(pending)):
                if next_index >= len(known.rows):
                    break
                if pending[j] == known.rows[next_index]:
                    physical = None
                    if rows[j].size() <= len(committed.parent.closed):
                        physical = Bits(0)
                        for bit in pending[j].indices():
                            physical.set(schedule.sampling_records.physical[bit])
                    committed.append(rows[j], known.values[next_index], physical)
                    if alt is not None:
                        alt.append(rows[j], known.values[next_index], physical)
                    next_index += 1
            for k in range(len(callback.outputs)):
                position = callback.outputs[k]
                var = dvar(dec_counter)
                dec_counter += 1
                dec_values[position] = var
                pf = schedule.transport.protocol_frames[position]
                for j in range(self.width):
                    if pf.x.bit(j):
                        frame_x[j] ^= var
        expressions = [(unit(r), zero) for r in schedule.sample_records]
        pending, rows, observed = round_flow(len(widths) - 1, expressions,
                                             [wvar(len(widths) - 1, t) for t in range(widths[-1])])
        observed_forms.append(observed)
        committed.synchronize(frame_x)

        # ---- output matrix ---------------------------------------------------
        out_forms: list[np.ndarray] = []
        self.known_slice = (0, len(known.values))
        out_forms.extend(known.values)
        n_obs = sum(len(o) for o in observed_forms)
        self.obs_slice = (len(out_forms), len(out_forms) + n_obs)
        out_forms.extend(f for o in observed_forms for f in o)
        caps_acc = schedule.caps_rows.get("acceptance", [])
        caps_fid = schedule.caps_rows.get("fidelity", [])
        self.caps_acc_slice = (len(out_forms), len(out_forms) + len(caps_acc))
        out_forms.extend(committed.value(r) for r in caps_acc)
        self.caps_fid_slice = (len(out_forms), len(out_forms) + len(caps_fid))
        out_forms.extend(committed.value(r) for r in caps_fid)
        self.contra_slice = (len(out_forms), len(out_forms) + len(committed.contradiction_rows))
        out_forms.extend(committed.rhs[i] for i in committed.contradiction_rows)
        # full committed-boundary values for the lean history lane (inject into
        # a fresh SamplingNetworkSession instead of replaying 1215 appends)
        self.rhs_all_slice = (len(out_forms), len(out_forms) + len(committed.rhs))
        out_forms.extend(committed.rhs)
        self.outcomes_all_slice = (len(out_forms), len(out_forms) + len(committed.boundary_outcomes))
        out_forms.extend(committed.boundary_outcomes)
        n_closed = len(committed.actual_closed)
        self.closed_slice = (len(out_forms), len(out_forms) + n_closed)
        out_forms.extend(committed.actual_closed)
        self.M = np.stack(out_forms) if out_forms else np.zeros((0, space.kw), np.uint64)
        # world-B tail: the committed-layer rows (everything past known/obs)
        # rebuilt from the alt layer; known/observed rows are shared
        tail_start = self.caps_acc_slice[0]
        if alt is not None:
            alt_tail: list[np.ndarray] = []
            alt_tail.extend(alt.value(r) for r in caps_acc)
            alt_tail.extend(alt.value(r) for r in caps_fid)
            alt_tail.extend(alt.rhs[i] for i in alt.contradiction_rows)
            alt_tail.extend(alt.rhs)
            alt_tail.extend(alt.boundary_outcomes)
            alt_tail.extend(alt.actual_closed)
            self.alt_tail_start = tail_start
            if (
                len(alt_tail) == self.M.shape[0] - tail_start
                and len(schedule.callbacks) == 1
            ):
                self.M2 = np.stack(alt_tail) if alt_tail else None
            else:
                # multi-callback world-B not modeled: no alt matrix; derive_batch
                # raises for shots that would need it (engine falls back to CPU)
                self.M2 = None
        else:
            self.M2 = None
            self.alt_tail_start = tail_start
        self.static_known_rows = list(known.rows)
        # static committed-boundary structure (identical every shot): shared
        # with the lean history lane for direct injection
        self.static_boundary_events = list(committed.boundary_events)
        self.static_pivots = list(committed.pivots)
        self.static_open_slots = list(committed.open_slots)
        self.static_closed_parts = list(committed.closed_parts)
        # sequential decision slot -> its protocol frame (callback.outputs[t])
        self.protocol_by_decision = [
            schedule.transport.protocol_frames[pos]
            for cb in schedule.callbacks for pos in cb.outputs
        ]
        self.noise = NoiseFrames(schedule, self.width)
        self._continuation_matrices(schedule)

    def _continuation_matrices(self, schedule):
        cont = schedule.target_continuation
        Wt = (cont.target_physical + cont.source_magic) if cont is not None else self.width
        self.target_width = Wt
        if cont is None:
            self.CMx = self.CMz = None
            return
        # four GF(2) maps: source-x/source-z bits gate DIFFERENT generator
        # frames (mgstate.py FrameContinuation.apply) — the source z bits must
        # not be folded into the source-x matrix
        w = self.width
        mxx = np.zeros((Wt, w), np.uint8)  # source X bit -> target X
        mxz = np.zeros((Wt, w), np.uint8)  # source X bit -> target Z
        mzx = np.zeros((Wt, w), np.uint8)  # source Z bit -> target X
        mzz = np.zeros((Wt, w), np.uint8)  # source Z bit -> target Z
        for j in range(min(len(cont.x), w)):
            mxx[:, j] ^= _unpack(cont.x[j].x, Wt)
            mxz[:, j] ^= _unpack(cont.x[j].z, Wt)
        for j in range(min(len(cont.z), w)):
            mzx[:, j] ^= _unpack(cont.z[j].x, Wt)
            mzz[:, j] ^= _unpack(cont.z[j].z, Wt)
        for j in range(cont.source_magic):
            if cont.source_physical + j < w:
                mxx[cont.target_physical + j, cont.source_physical + j] ^= 1
                mzz[cont.target_physical + j, cont.source_physical + j] ^= 1
        # stacked [source X | source Z] so one matmul per target component
        self.CMx = np.concatenate([mxx, mzx], axis=1).astype(np.float32)
        self.CMz = np.concatenate([mxz, mzz], axis=1).astype(np.float32)

    # ---------------------------------------------------------------- runtime
    def derive_batch(self, snapshots):
        """Evaluate the synthesized operators for a batch of S1 snapshots.

        Returns numpy arrays: frame_x/frame_z (B, width), known (B, n_known),
        observed (per round lists), caps_acc/caps_fid (B, n), contradictions
        (B,), actual_closed (B, n_closed), common (B, magic_slots) int64 and
        target_x/target_z (B, target_width).
        """
        B = len(snapshots)
        K1 = self.space.kw
        lanes = np.zeros((B, K1), np.uint64)
        # the const lane bit gates every form's constant part into the AND —
        # without it the feedback frame / sector base / rhs constants vanish
        _set_bit(lanes[0], self.space.const_bit)
        if B > 1:
            lanes[:, :] = lanes[0:1]
        roff = self.round_offsets()
        for b, snap in enumerate(snapshots):
            for r in range(min(len(snap.words), len(self.round_widths))):
                word = snap.words[r]
                data = (np.unpackbits(word.w.astype("<u8").view(np.uint8), bitorder="little")
                        if word.w.size else np.zeros(0, np.uint8))
                n = min(len(data), self.round_widths[r])
                _set_bits(lanes[b], roff[r], data[:n])
        dcol = self.Wd + self.width + self.sector_dim
        for b, snap in enumerate(snapshots):
            for t in range(min(len(snap.protocol_decisions), self.n_dec)):
                if snap.protocol_decisions[t]:
                    _set_bit(lanes[b], dcol + t)
        scol = self.Wd + self.width
        for b, snap in enumerate(snapshots):
            data = (np.unpackbits(snap.sector_coordinates.w.astype("<u8").view(np.uint8), bitorder="little")
                    if snap.sector_coordinates.w.size else np.zeros(0, np.uint8))
            n = min(len(data), self.sector_dim)
            _set_bits(lanes[b], scol, data[:n])
        fx, fz, nx, nz = self.noise.batch_frames(
            [list(s.selected_actions) for s in snapshots],
            self.schedule.transport.feedback_constant,
            self.protocol_by_decision,
            [list(s.protocol_decisions) for s in snapshots],
        )
        for b in range(B):
            _set_bits(lanes[b], self.Wd, nx[b])
        out_bits = _eval_forms(self.M, lanes)
        # per-shot world select: g = [round-0 frame (feedback ^ pure noise) is
        # EMPTY] — those shots early-outed the real round-0 synchronize and
        # folded the accumulated (protocol) delta at the sample round instead
        fb_bits = _unpack(self.schedule.transport.feedback_constant.x, self.width)
        g = (nx == fb_bits).all(axis=1)
        if getattr(self, "_disable_alt", False):
            g = np.zeros_like(g)
        if g.any():
            if self.M2 is None:
                raise ValueError(
                    "world-B committed state required but not synthesized "
                    "(multi-callback schedules are not modeled); use the CPU derive lane"
                )
            alt_bits = _eval_forms(self.M2, lanes)
            sel = g[:, None].astype(np.uint8)
            tail = self.alt_tail_start
            out_bits[:, tail:] ^= sel * (out_bits[:, tail:] ^ alt_bits)
        known = out_bits[:, self.known_slice[0]:self.known_slice[1]]
        obs = out_bits[:, self.obs_slice[0]:self.obs_slice[1]]
        observed = []
        pos = 0
        for cnt in self.expr_counts:
            observed.append(obs[:, pos:pos + cnt].tolist())
            pos += cnt
        caps_acc = out_bits[:, self.caps_acc_slice[0]:self.caps_acc_slice[1]]
        caps_fid = out_bits[:, self.caps_fid_slice[0]:self.caps_fid_slice[1]]
        contradictions = out_bits[:, self.contra_slice[0]:self.contra_slice[1]].sum(axis=1)
        actual_closed = out_bits[:, self.closed_slice[0]:self.closed_slice[1]]
        mx = fx[:, self.physical:self.width]
        mz = fz[:, self.physical:self.width]
        magic = np.asarray(self.schedule.plan_magic, np.int64)
        common = (np.where(mx > 0, (-magic)[None, :], magic[None, :]) + 4 * mz) % 8
        if self.CMx is not None:
            src = np.concatenate([fx, fz], axis=1).astype(np.float32)
            tgt_x = (src @ self.CMx.T) % 2.0
            tgt_z = (src @ self.CMz.T) % 2.0
            tgt_x = np.ascontiguousarray(tgt_x.astype(np.uint8))
            tgt_z = np.ascontiguousarray(tgt_z.astype(np.uint8))
        else:
            tgt_x, tgt_z = fx, fz
        rhs_all = out_bits[:, self.rhs_all_slice[0]:self.rhs_all_slice[1]]
        outcomes_all = out_bits[:, self.outcomes_all_slice[0]:self.outcomes_all_slice[1]]
        return {
            "frame_x": fx, "frame_z": fz, "known": known, "observed": observed,
            "caps_acc": caps_acc, "caps_fid": caps_fid,
            "contradictions": contradictions.astype(np.int64),
            "actual_closed": actual_closed, "common": common.astype(np.int64),
            "target_x": tgt_x, "target_z": tgt_z,
            "rhs_all": rhs_all.astype(np.int64), "outcomes_all": outcomes_all.astype(np.int64),
        }

    def round_offsets(self):
        if not hasattr(self, "_round_offsets"):
            offs = []
            total = 0
            for w in self.round_widths:
                offs.append(total)
                total += w
            self._round_offsets = offs
        return self._round_offsets

    # ---------------------------------------------------------------- engine helpers
    def frame_at(self, out, k: int):
        """Frame object for shot k (CPU fallback lanes consume Frame inputs)."""
        from .mgnetwork import Frame

        fr = Frame()
        fr.x = _bits_from_bits(out["frame_x"][k])
        fr.z = _bits_from_bits(out["frame_z"][k])
        return fr

    def target_frame_at(self, out, k: int):
        from .mgnetwork import Frame

        fr = Frame()
        fr.x = _bits_from_bits(out["target_x"][k])
        fr.z = _bits_from_bits(out["target_z"][k])
        return fr

    def history_session(self, snapshot, out, k: int):
        """Lean history lane: a fresh ``SamplingNetworkSession`` with the
        committed boundary injected from the batched derive output.

        The boundary structure (events/pivots/closed parts) is shot-independent
        (synthesized once); only rhs/outcomes/actual_closed/contradictions vary
        and arrive as evaluated bits.  ``update`` is additive-telescoping (magic
        phase deltas + XOR base flips), so skipping the intermediate round
        updates and letting ``mass_committed -> weighted -> update(final frame)``
        telescope in one step reproduces the chained state exactly."""
        from .mgstate import SamplingNetworkSession, xors
        from .mgbits import Bits
        from .mgnetwork import Frame

        sector = self.schedule.sector_support.base ^ xors(
            self.schedule.sector_support.columns, snapshot.sector_coordinates
        )
        sess = SamplingNetworkSession(self.schedule.sampling_plan, self.schedule.plan_magic, sector)
        c = sess.committed
        c.rhs = out["rhs_all"][k].tolist()
        c.boundary.events = list(self.static_boundary_events)
        c.boundary.outcomes = out["outcomes_all"][k].tolist()
        ac = Bits(0)
        for j in np.nonzero(out["actual_closed"][k])[0]:
            ac.set(int(j))
        c.actual_closed = ac
        c.contradictions = int(out["contradictions"][k])
        c.boundary.zero = c.contradictions != 0
        c.closed_parts = list(self.static_closed_parts)
        c.pivots = list(self.static_pivots)
        c.open_slots = list(self.static_open_slots)
        fr = self.frame_at(out, k)
        c.previous_x = Bits(fr.x)
        sess.previous = Frame()
        return sess, fr


def _set_bit(lane: np.ndarray, i: int):
    lane[i >> 6] |= np.uint64(1) << np.uint64(i & 63)


def _bits_from_bits(row: np.ndarray):
    """(width,) uint8 0/1 row -> Bits via packed little-endian words."""
    from .mgbits import Bits

    if not len(row):
        return Bits(0)
    packed = np.packbits(row.astype(np.uint8), bitorder="little")
    n = (len(packed) + 7) // 8
    packed = np.concatenate([packed, np.zeros(n * 8 - len(packed), np.uint8)])
    words = packed.view("<u8")
    return Bits(words.astype(np.uint64))


def _set_bits(lane: np.ndarray, off: int, data: np.ndarray):
    for i in np.nonzero(data)[0]:
        j = off + int(i)
        lane[j >> 6] |= np.uint64(1) << np.uint64(j & 63)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _eval_forms(M: np.ndarray, lanes: np.ndarray) -> np.ndarray:
    """(n, kw) forms ^ (B, kw) lanes -> (B, n) bits, chunked over lanes.

    The form value is the popcount parity of the AND over every bit;
    popcount is additive mod 2 under word XOR, so reduce words first and
    popcount the result (a bare `& 1` would be the column-0 parity instead).
    """
    n = M.shape[0]
    out = np.zeros((lanes.shape[0], n), np.uint8)
    step = max(1, (1 << 26) // max(n * M.shape[1], 1))
    for s in range(0, lanes.shape[0], step):
        e = min(lanes.shape[0], s + step)
        red = np.bitwise_xor.reduce(lanes[s:e, None, :] & M[None, :, :], axis=2)
        red = red.reshape(red.shape + (1,)).view(np.uint8)
        out[s:e] = (_POP[red].sum(axis=2, dtype=np.uint64) & 1).astype(np.uint8)
    return out
