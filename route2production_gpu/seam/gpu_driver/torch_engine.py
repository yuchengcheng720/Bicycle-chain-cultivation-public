# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Reimplementation in PyTorch of logic of magna (https://github.com/itpyi/magna,
# commit 5684747, MPL-2.0), from the files under core/magna/native/:
#   evaluate/query_compiler.hpp
#   evaluate/resource_certificate.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Batched GPU evaluation of the 13 queries (B lanes) — torch engine.

Exact batched replay of the per-query computation
graphs over shots, per the CPU reference modules (``mgnetwork`` /
``mgphase`` / ``mgcontraction``):

* rhs / consistency / solve — synthesized fixed operators (fp32 0/1
  matmuls mod 2, exact while sums < 2^24);
* ``CompiledNetwork.reduce`` — qvalue quadratic form, mod-8 constants, the
  magic loop and ``phase_add_even`` with static increment rows and per-lane
  coefficients (query_compiler.hpp:153-280);
* certificate transport — even-delta path (resource_certificate.hpp:56-63);
* ``phase_states`` contraction path — pullback fast path, ``matches``, and the
  precompiled ``CliffordContraction::evaluate`` step replay batched over lanes;
* ``evaluate_fixed`` — the acceptance/fidelity fixed-certificate fast path
  (query_compiler.hpp:285-343) batched;
* ``boundary_sum`` over empty rows — the all-hidden Gaussian sum as a
  precompiled step replay (the term upper equals the contraction's compiled
  upper, so the elimination structure is static; per-lane ``matches``);
* Z[omega] accumulation — 4x int64 coefficients + int64 power with per-lane
  alignment (asserted |c| < 2^40, the int64 export bound).

Dynamic branches (transport miss, ``matches`` failure, entries carrying
parities/constraints, non-empty event rows in boundary_sum, ``keep`` rows in
reduce) fall back to the CPU reference for that lane and are counted per
query in the returned fallback report.  The history query (Q1: session
init/update + committed-echelon boundary_sum) evaluates through the CPU
reference path in v1 — its ``weighted`` contraction is the same step-replay
semantics but is not batched.

Memory: per-lane packed uppers dominate (B, n, words) int64; shots are
processed in chunks sized to ~1 GiB (B <= 4096 per chunk).
"""
from __future__ import annotations

import torch

from .mgbits import Bits, unit
from .mgcontraction import CliffordContraction, Ket
from .mgalgebra import Quadratic
from .mgnetwork import (
    CompiledNetwork,
    Frame,
    TracePairingKernel,
    boundary_sum as cpu_boundary_sum,
    expand_trace_query,
)
from .mgphase import PhaseTensor, phase_states as cpu_phase_states
from .mgscalar import Scalar

WORDS_BUDGET_BYTES = 1 << 30
MAX_CHUNK = 4096


# --------------------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------------------
def _popcount64(x: torch.Tensor) -> torch.Tensor:
    lo = x & 0xFFFFFFFF
    hi = (x >> 32) & 0xFFFFFFFF

    def pc32(v: torch.Tensor) -> torch.Tensor:
        v = v - ((v >> 1) & 0x55555555)
        v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
        v = (v + (v >> 4)) & 0x0F0F0F0F
        return (v * 0x01010101) >> 24

    return pc32(lo) + pc32(hi)


def _bits_f32(mask: Bits, width: int, device) -> torch.Tensor:
    # staged on host, ONE copy to device: the per-bit `out[j] = 1.0` device
    # writes made kernel construction both slow and a hot sync point
    import numpy as _np

    row = _np.zeros(width, _np.uint8)
    for j in mask.indices():
        if j < width:
            row[j] = 1
    return torch.from_numpy(row).to(device=device, dtype=torch.float32)


def _rows_f32(rows, width: int, device) -> torch.Tensor:
    import numpy as _np

    out = _np.zeros((len(rows), width), _np.uint8)
    for i, row in enumerate(rows):
        for j in row.indices():
            if j < width:
                out[i, j] = 1
    return torch.from_numpy(out).to(device=device, dtype=torch.float32)


def _w64(v: int) -> int:
    """A uint64 word as a signed int64 lane value (two's complement)."""
    v &= 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= (1 << 63) else v


def _packed(rows, words: int, device) -> torch.Tensor:
    import numpy as _np

    if not rows:
        return torch.zeros((0, words), dtype=torch.int64, device=device)
    out = _np.zeros((len(rows), words), _np.int64)
    for i, row in enumerate(rows):
        for w in range(min(words, row.w.size)):
            out[i, w] = _w64(int(row.w[w]))
    return torch.from_numpy(out).to(device=device, dtype=torch.int64)


def _row_above_words(row: Bits, j: int, words: int) -> list[int]:
    out = [0] * words
    wj = j >> 6
    for w in range(words):
        v = int(row.w[w]) if w < row.w.size else 0
        if w < wj:
            v = 0
        elif w == wj:
            v &= (~((1 << ((j & 63) + 1)) - 1)) & 0xFFFFFFFFFFFFFFFF
        out[w] = v
    return out


class IncrStructure:
    """One static phase_add_even increment row with per-lane coefficients."""

    __slots__ = ("indices", "above", "idx_t")

    def __init__(self, row: Bits, n: int, words: int, device):
        self.indices = [j for j in row.indices() if j < n]
        self.above = torch.tensor(
            [[_w64(v) for v in _row_above_words(row, j, words)] for j in self.indices],
            dtype=torch.int64,
            device=device,
        ) if self.indices else torch.zeros((0, words), dtype=torch.int64, device=device)
        # cached device index tensor: the magic loops used to rebuild it per
        # call (an H2D copy per slot), which dominated small-batch launch time
        self.idx_t = torch.tensor(self.indices, dtype=torch.long, device=device)


class StepSchedule:
    """A precompiled CliffordContraction replayable over lanes.

    All per-step device tensors (neighbor/support index lists, coefficient
    vectors) are built once here: the batched evaluate() used to rebuild them
    per call, which dominated the query-layer time in small-tensor launches."""

    def __init__(self, clifford: CliffordContraction, n: int, device):
        self.n = n
        self.words = (n + 63) // 64
        self.device = device
        self.steps = clifford.steps
        self.h = [s.h for s in clifford.steps]
        self.p = [s.p for s in clifford.steps]
        self.odd = [s.odd for s in clifford.steps]
        self.parity = torch.tensor(clifford.parity, dtype=torch.int64, device=device)
        self.keep = torch.tensor(clifford.keep, dtype=torch.long, device=device)
        self._clifford_upper = clifford.upper
        self.n_keep = len(clifford.keep)
        # cached per-step tensors (index lists + coefficient vectors)
        self._cache = []
        for s in clifford.steps:
            if s.odd:
                nb = torch.tensor(s.neighbors.indices(), dtype=torch.long, device=device)
                self._cache.append((nb, torch.tensor([1], dtype=torch.int64, device=device)))
            else:
                js = sorted(set(s.support.indices()) | set(s.neighbors.indices()))
                idx = torch.tensor(js, dtype=torch.long, device=device)
                sj = torch.tensor([s.support.bit(j) for j in js], dtype=torch.int64, device=device)
                nj = torch.tensor([s.neighbors.bit(j) for j in js], dtype=torch.int64, device=device)
                col = _packed([s.column], (s.column.size() + 63) // 64 or 1, device) if s.column.size() else None
                self._cache.append((idx, sj, nj, col))

    def matches(self, linear: torch.Tensor, upper_eq: torch.Tensor) -> torch.Tensor:
        par = linear & 1
        return ((par == self.parity.unsqueeze(0)).all(dim=1)) & upper_eq

    def evaluate(
        self,
        base: torch.Tensor | None,
        linear: torch.Tensor,
        power: torch.Tensor,
        phase: torch.Tensor,
    ):
        """Batched ``CliffordContraction::evaluate``.

        linear (B, n) int64 (mod-4 values); base (B, Wb) int64 packed or None;
        power/phase (B,) int64.  Returns (zero, base, power, phase, keep_linear).
        """
        l = linear.clone()
        B = linear.shape[0]
        zero = torch.zeros(B, dtype=torch.bool, device=self.device)
        one = torch.ones(1, dtype=torch.int64, device=self.device)
        for i, s in enumerate(self.steps):
            if s.odd:
                nb, _ = self._cache[i]
                lh = l[:, s.h]
                sign = torch.where(lh == 1, -one, one)
                if nb.numel():
                    l[:, nb] = (l[:, nb] + sign.unsqueeze(1)) & 3
                power = power + 1
                phase = phase + torch.where(lh == 1, one, -one)
                continue
            power = power + 2
            lh = l[:, s.h]
            rhs = lh >> 1
            if s.p >= self.n:
                zero = zero | (rhs != 0)
                continue
            lp = l[:, s.p]
            phase = phase + 2 * rhs * lp
            idx, sj, nj, col = self._cache[i]
            if idx.numel():
                lpv = lp.unsqueeze(1)
                rhsv = rhs.unsqueeze(1)
                delta = lpv * sj + 2 * sj * nj + 2 * rhsv * (nj ^ ((lpv & 1) * sj))
                l[:, idx] = (l[:, idx] + delta) & 3
            if base is not None and col is not None:
                if col.shape[1] != base.shape[1]:
                    col = _packed([s.column], base.shape[1], self.device)
                mask = (rhs != 0).unsqueeze(1)
                base = base ^ torch.where(mask, col, torch.zeros_like(col))
        if self.keep.numel():
            l = l[:, self.keep]
        elif l.shape[1]:
            l = torch.zeros((l.shape[0], 0), dtype=torch.int64, device=self.device)
        return zero, base, power, phase & 7, l

    def output_upper(self, device=None) -> torch.Tensor:
        """The compiled output upper (keep-indexed) as packed (n_keep, words)."""
        device = device or self.device
        words = (self.n_keep + 63) // 64
        return _packed(self._clifford_upper, words, device)


class _CertificateTables:
    """Static certificate tensors used by the batched paths."""

    def __init__(self, cert, kernel=None, device="cuda"):
        self.cert = cert
        ref = cert.reference
        self.dim = cert.dimension
        self.words_c = (self.dim + 63) // 64
        self.quotient_linear = torch.tensor(ref.quotient.linear, dtype=torch.int64, device=device)
        self.quotient_upper = _packed(ref.quotient.upper, self.words_c, device)
        self.cert_linear = torch.tensor(cert.linear, dtype=torch.int64, device=device)
        self.cert_upper = _packed(cert.upper, self.words_c, device)
        self.contraction = ref.contraction
        self.entries = ref.entries
        self.pulled_linear = None
        self.change_f32 = None
        self.steps: StepSchedule | None = None
        self.dimension_ok = False
        if ref.contraction is not None:
            self.dimension_ok = ref.contraction.dimension == kernel.n
            self.pulled_linear = torch.tensor(
                ref.contraction.pulled_reference.linear, dtype=torch.int64, device=device
            )
            self.change_f32 = _rows_f32(ref.contraction.change, ref.contraction.dimension, device)
            self.steps = StepSchedule(ref.contraction.clifford, ref.contraction.dimension, device)
            n = ref.contraction.dimension
            pulled = ref.contraction.pulled_reference
            coupled = torch.zeros(n, dtype=torch.bool, device=device)
            for j in range(min(n, len(pulled.upper))):
                if pulled.upper[j].size() or (pulled.linear[j] & 1):
                    coupled[j] = True
                for h in pulled.upper[j].indices():
                    if h < n:
                        coupled[h] = True
            self.coupled = coupled
            self.columns_empty = torch.tensor(
                [c.empty() for c in ref.contraction.columns], dtype=torch.bool, device=device
            )


class NetworkKernel:
    """Static GPU tensors + batched evaluation for one CompiledNetwork."""

    def __init__(self, net: CompiledNetwork, device="cuda"):
        self.net = net
        self.device = device
        self.n = net.event_support.n  # traced dimension (event_support space)
        self.n_restricted = len(net.event_support.factor.kernel)
        self.n_events = len(net.boundary.events)
        self.n_keep = len(net.boundary.keep)
        self.words = (self.n + 63) // 64
        self.words_r = (self.n_restricted + 63) // 64
        s_cols = [net.event_support.factor.solve(unit(a)) for a in range(self.n_events)]
        S = torch.zeros((self.n_events, self.n), dtype=torch.float32, device=device)
        for a, col in enumerate(s_cols):
            for j in col.indices():
                S[a, j] = 1.0
        self.S = S
        self.zeros_rows = _rows_f32(net.event_support.factor.zeros, self.n_events, device)
        self.ref_outcome_bits = torch.tensor(
            [net.traced.clifford.boundary[self.n_keep + j][1] for j in range(self.n_events)],
            dtype=torch.int64,
            device=device,
        )
        m = net.maps
        self.event_polar = _rows_f32(m.event_polar, self.n, device)
        self.traced_linear = torch.tensor(net.traced.clifford.linear, dtype=torch.float32, device=device)
        ju, ku = [], []
        for j in range(self.n):
            for k in net.traced.clifford.upper[j].indices():
                if k < self.n:
                    ju.append(j)
                    ku.append(k)
        self.qv_ju = torch.tensor(ju, dtype=torch.long, device=device)
        self.qv_ku = torch.tensor(ku, dtype=torch.long, device=device)
        self.restricted_linear = torch.tensor(net.restricted.clifford.linear, dtype=torch.int64, device=device)  # (n_r,)
        self.restricted_upper = _packed(net.restricted.clifford.upper, self.words_r, device)
        self.restricted_constant = int(net.restricted.clifford.constant)
        self.restricted_power = int(net.restricted.clifford.power)
        self.keep_rows = _rows_f32(net.boundary.keep, net.physical, device)
        self.event_rows_physical = _rows_f32(net.boundary.events, net.physical, device)
        self.spec_x = _bits_f32(net.boundary.x, net.physical, device)
        self.spec_z = _bits_f32(net.boundary.z, net.physical, device)
        self.traced_boundary_keep = _rows_f32(
            [a for a, _ in net.traced.clifford.boundary[: self.n_keep]], self.n, device
        )
        self.magic_count = len(net.magic)
        self.bra_magic = _rows_f32(m.bra_magic, self.n, device)
        self.ket_magic = _rows_f32(m.ket_magic, self.n, device)
        self.bra_offsets = torch.tensor(net.bra_offsets, dtype=torch.int64, device=device)
        self.ket_offsets = torch.tensor(net.ket_offsets, dtype=torch.int64, device=device)
        self.reference_exponents = torch.tensor(net.reference_exponents, dtype=torch.int64, device=device)
        # plain-list mirrors: the magic loops read these as Python ints; indexing
        # the device tensors forced a GPU sync per magic slot (~160/call)
        self.bra_offsets_l = list(net.bra_offsets)
        self.ket_offsets_l = list(net.ket_offsets)
        self.reference_exponents_l = list(net.reference_exponents)
        self.merged_rows = [m.bra_reduced[j] == m.ket_reduced[j] for j in range(self.magic_count)]
        # per-slot increment structures: [(which, IncrStructure)] and matched coeffs
        self.incr: list[list[tuple[int, IncrStructure]]] = []
        for j in range(self.magic_count):
            entries = [(0, IncrStructure(m.bra_reduced[j], self.n_restricted, self.words_r, device))]
            if not self.merged_rows[j]:
                entries.append((1, IncrStructure(m.ket_reduced[j], self.n_restricted, self.words_r, device)))
            self.incr.append(entries)
        self.phase_constant = int(net.phase_constant)
        self.joint = _CertificateTables(net.joint, self, device) if net.joint else None
        fixed_cert = net.fixed_certificate()
        self.fixed = _CertificateTables(fixed_cert, self, device) if fixed_cert else None
        # Gaussian schedules for boundary_sum terms, keyed by term index
        self._gauss: dict[int, StepSchedule] = {}
        self._dyn_fixed: dict = {}     # fixed-path rebuilt contractions
        self._dyn_boundary: dict = {}  # their boundary Gaussian schedules
        self.absorb_stages = AbsorbStages(net, device) if net.joint is not None else None
        self.fallbacks = 0

    # -- batched reduce ---------------------------------------------------------
    def reduce_batch(
        self,
        frame_x: torch.Tensor,
        frame_z: torch.Tensor,
        outcomes: torch.Tensor,
        exponents: torch.Tensor,
        common_exp: torch.Tensor | None,
    ):
        B = frame_x.shape[0]
        device = self.device
        n, E = self.n, self.n_events
        fx = frame_x[:, : self.net.physical]  # magic columns excluded from event parities
        parity_events = (fx @ self.event_rows_physical.t()) % 2.0
        rhs = (outcomes ^ self.ref_outcome_bits.unsqueeze(0) ^ parity_events.to(torch.int64)) & 1
        rhs_f = rhs.to(torch.float32)
        if self.zeros_rows.shape[0]:
            consistent = (((self.zeros_rows @ rhs_f.t()).t() % 2.0) < 0.5).all(dim=1)
        else:
            consistent = torch.ones(B, dtype=torch.bool, device=device)
        shift = (rhs_f @ self.S) % 2.0
        linear = self.restricted_linear.unsqueeze(0).expand(B, self.n_restricted).contiguous()
        pol = (shift @ self.event_polar.t()) % 2.0
        linear = (linear + 2 * pol.to(torch.int64)) & 3
        lin_sum = shift @ self.traced_linear
        if self.qv_ju.numel():
            qv = (shift[:, self.qv_ju] * shift[:, self.qv_ku]).sum(dim=1)
        else:
            qv = torch.zeros(B, dtype=torch.float32, device=device)
        pauli = ((frame_z[:, : self.net.physical] @ self.spec_x.t()) % 2.0 + (fx @ self.spec_z.t()) % 2.0) % 2.0
        # qvalue = (L + 2P) mod 4 with L = sum l_j over shift, P = sum of
        # parities — so 2*qvalue = (2L + 4*(P mod 2)) mod 8 and P mod 2 == qv.
        constant = (
            self.restricted_constant
            + 2 * lin_sum.to(torch.int64)
            + 4 * (qv.to(torch.int64) & 1)
            + 4 * pauli.to(torch.int64)
            + self.phase_constant
        ) % 8
        upper = self.restricted_upper.unsqueeze(0).expand(B, self.n_restricted, self.words_r).contiguous()
        const_extra = torch.zeros(B, dtype=torch.int64, device=device)
        coeff_lists: list[list[torch.Tensor]] = []
        for j in range(self.magic_count):
            if self.net.physical + j < frame_x.shape[1]:
                xbit = frame_x[:, self.net.physical + j].to(torch.int64)
                zbit = frame_z[:, self.net.physical + j].to(torch.int64)
            else:
                xbit = torch.zeros(B, dtype=torch.int64, device=device)
                zbit = torch.zeros(B, dtype=torch.int64, device=device)
            if common_exp is not None:
                actual = common_exp[:, j]
            else:
                actual = (torch.where(xbit > 0, -exponents[j], exponents[j]) + 4 * zbit) % 8
            reference = self.reference_exponents_l[j]
            before_bra = self.bra_offsets_l[j]
            before_ket = self.ket_offsets_l[j]
            shift_bra = ((shift @ self.bra_magic[j].unsqueeze(1)) % 2.0).squeeze(1).to(torch.int64) & 1
            shift_ket = ((shift @ self.ket_magic[j].unsqueeze(1)) % 2.0).squeeze(1).to(torch.int64) & 1
            after_bra = before_bra ^ shift_bra
            after_ket = before_ket ^ shift_ket
            signed_actual_b = actual * torch.where(after_bra > 0, -1, 1)
            signed_actual_k = actual * torch.where(after_ket > 0, -1, 1)
            bra = (-(signed_actual_b - reference * (-1 if before_bra else 1))) % 8
            ket = (signed_actual_k - reference * (-1 if before_ket else 1)) % 8
            const_extra = (
                const_extra
                - (actual * after_bra - reference * before_bra)
                + (actual * after_ket - reference * before_ket)
            )
            if self.merged_rows[j]:
                coeff_lists.append([(bra + ket) % 8])
            else:
                coeff_lists.append([bra, ket])
        for j in range(self.magic_count):
            for (which, inc), c in zip(self.incr[j], coeff_lists[j]):
                c4 = (c % 8) // 2
                if inc.indices:
                    # branchless masked application (c4 in [0,3]; a zero adds
                    # nothing) -- an `if odd.any()` branch would force a device
                    # sync per magic slot
                    linear[:, inc.idx_t] = (linear[:, inc.idx_t] + c4.clamp(0, 3).unsqueeze(1)) & 3
                    mask = ((c4 & 1) != 0).unsqueeze(1).unsqueeze(2)
                    upper[:, inc.idx_t, :] ^= mask * inc.above.unsqueeze(0)
        constant = (constant + const_extra) % 8
        power = torch.full((B,), self.restricted_power, dtype=torch.int64, device=device)
        return {
            "linear": linear,
            "upper": upper,
            "constant": constant,
            "power": power,
            "shift": shift,
            "consistent": consistent,
        }

    # -- transport (even path) ----------------------------------------------------
    def transport_batch(self, cert: _CertificateTables, fields: dict):
        linear = (cert.quotient_linear.unsqueeze(0) + fields["linear"] - cert.cert_linear.unsqueeze(0)) & 3
        upper = cert.quotient_upper.unsqueeze(0) ^ fields["upper"] ^ cert.cert_upper.unsqueeze(0)
        return {
            "linear": linear,
            "upper": upper,
            "constant": fields["constant"].clone(),
            "power": fields["power"].clone(),
        }

    # -- phase_states contraction path ---------------------------------------------
    def phase_states_batch(self, cert: _CertificateTables, fields: dict, base_bits: torch.Tensor | None):
        """Returns (batch dict or None, ok mask).  Handles the contraction path
        with parities-free entries (rank-0 single entry or empty entries)."""
        B = fields["linear"].shape[0]
        device = self.device
        if cert.contraction is None or cert.steps is None:
            return None, torch.zeros(B, dtype=torch.bool, device=device)
        for entry in cert.entries:
            if entry.parities or entry.constraints:
                return None, torch.zeros(B, dtype=torch.bool, device=device)
        # pullback fast path: per-lane upper == reference upper (no toggles)
        upper_eq = (fields["upper"] == cert.quotient_upper.unsqueeze(0)).all(dim=2).all(dim=1)
        delta = (fields["linear"] - cert.quotient_linear.unsqueeze(0)) % 4
        even = ((delta & 1) == 0).all(dim=1)
        ok = upper_eq & even
        signs = (delta == 2).to(torch.float32)
        lin = cert.pulled_linear.unsqueeze(0).expand(B, -1).contiguous()
        if cert.change_f32.shape[0]:
            change_parity = (signs @ cert.change_f32.t()).to(torch.int64) & 1  # (B, Wchange)
            w = min(change_parity.shape[1], lin.shape[1])
            if w:
                lin = torch.cat(
                    [(lin[:, :w] + 2 * change_parity[:, :w]) & 3, lin[:, w:]], dim=1
                )
        matches = cert.steps.matches(lin, ok)
        ok = ok & matches
        # isolated/required: character = 0 (no parities) — require required == 0
        isolated = (~cert.coupled) & cert.columns_empty
        if bool(isolated.any()):
            req = (lin == 2) & isolated.unsqueeze(0)
            ok = ok & ~req.any(dim=1)
        return {
            "linear": lin,
            "power": fields["power"].clone(),
            "constant": fields["constant"].clone(),
            "base": base_bits,
        }, ok

    # -- boundary_sum (empty rows) Gaussian -----------------------------------------
    def gaussian_schedule(self, term_index: int, ket: Ket):
        if term_index not in self._gauss:
            q = Quadratic(0, list(ket.linear), [Bits(u) for u in ket.upper])
            self._gauss[term_index] = StepSchedule(
                CliffordContraction([Bits(0) for _ in ket.columns], q),
                len(ket.columns),
                self.device,
            )
        return self._gauss[term_index]

    def _dyn_fixed_group(self, cert: _CertificateTables, pulled):
        """One distinct pulled structure of the fixed-path dynamic lanes
        (native ``phase_states`` restrict_q branch): the rebuilt contraction
        as a StepSchedule plus its isolated-row mask.  Cached per structure;
        None when the structure cannot be compiled (caller keeps CPU lanes)."""
        key = (
            bytes(int(v) & 1 for v in pulled.linear),
            b"".join(u.w.tobytes() for u in pulled.upper),
        )
        if key in self._dyn_fixed:
            return self._dyn_fixed[key]
        from .mgcontraction import CliffordContraction
        from .mgalgebra import Quadratic
        from .mgbits import Bits

        plan = cert.cert.reference.contraction
        quad = Quadratic(0, list(pulled.linear), [Bits(u) for u in pulled.upper])
        cliff = plan.clifford if plan.clifford.matches(quad) else CliffordContraction(plan.columns, quad)
        try:
            sched_c = StepSchedule(cliff, cert.dim, self.device)
        except Exception:  # noqa: BLE001 — unbatchable structure stays CPU
            self._dyn_fixed[key] = None
            return None
        # coupled/isolated from the pulled quadratic (native phase_states)
        n = cert.dim
        coupled = Bits(0)
        for j in range(min(n, len(pulled.upper))):
            if pulled.upper[j].size() or (pulled.linear[j] & 1):
                coupled.set(j)
            coupled |= pulled.upper[j]
        isolated = torch.tensor(
            [bool(plan.columns[j].empty() and not coupled.bit(j)) for j in range(n)],
            dtype=torch.bool, device=self.device,
        )
        out = (sched_c, isolated, key)
        self._dyn_fixed[key] = out
        return out

    def _dyn_boundary_schedule(self, group_key, lk_rep: list[int], n_keep: int):
        """Boundary Gaussian for one (structure, keep-parity) sub-group,
        mirroring gaussian_schedule(0, ket) with the rebuilt contraction's
        kept linear/upper.  Cached; None when unbatchable."""
        key = (group_key, bytes(int(v) & 1 for v in lk_rep))
        if key in self._dyn_boundary:
            return self._dyn_boundary[key]
        from .mgcontraction import CliffordContraction
        from .mgalgebra import Quadratic
        from .mgbits import Bits

        try:
            sched = StepSchedule(
                CliffordContraction(
                    [Bits(0) for _ in range(n_keep)],
                    Quadratic(0, [int(v) for v in lk_rep], [Bits(u) for u in self._dyn_fixed[group_key][0]._clifford_upper]),
                ),
                n_keep,
                self.device,
            )
        except Exception:  # noqa: BLE001
            sched = None
        self._dyn_boundary[key] = sched
        return sched

    def boundary_sum_empty_batch(
        self, schedule: StepSchedule, linear: torch.Tensor, upper_static: torch.Tensor,
        power: torch.Tensor, phase: torch.Tensor, coeff: Scalar
    ):
        """The all-hidden Gaussian of one term with STATIC upper (batched).

        linear (B, n) per-lane; upper_static (n, W) shared; phase excludes the
        +2*q.constant term (zero for the identity restrict).  Returns
        (coeffs, powers, ok)."""
        B = linear.shape[0]
        device = self.device
        upper_eq = torch.ones(B, dtype=torch.bool, device=device)
        matches = schedule.matches(linear, upper_eq)
        zero, _, power_out, phase_out, _ = schedule.evaluate(None, linear, power, phase)
        ok = matches & ~zero
        coeffs, powers = _omega_batch(phase_out, power_out)
        if coeff is not None and not (coeff.c == (0, 0, 0, 0) and coeff.power == 0):
            cc, cp = scalar_to_tensors(coeff, B, device)
            coeffs, powers = _scalar_mul_batch(cc, cp, coeffs, powers)
        return coeffs, powers, ok


class AbsorbStage:
    """One absorb stage of a parity-uniform network.

    ``absorb_phase`` on empty-boundary rank-0 systems (the moment regime)
    reduces per stage to: transport the stage certificate onto the working
    tensor (even path), then contract the all-hidden Gaussian over
    (q.linear, q.upper).  With uniform parity (all-even linear, no upper
    toggles) the Gaussian structure is fixed and replays as steps."""

    def __init__(self, cert: _CertificateTables, device):
        self.cert = cert
        self.n = cert.dim
        self.words = cert.words_c
        self.sched = StepScheduleFromQuotient(cert, device)


def StepScheduleFromQuotient(cert: _CertificateTables, device) -> StepSchedule:
    from .mgcontraction import CliffordContraction
    from .mgalgebra import Quadratic

    q = cert.cert.reference.quotient
    quad = Quadratic(0, list(q.linear), [Bits(u) for u in q.upper])
    sched = StepSchedule(CliffordContraction([Bits(0) for _ in range(cert.dim)], quad), cert.dim, device)
    return sched


class AbsorbStages:
    """The recorded stage walk of one moment network's absorb."""

    def __init__(self, net: CompiledNetwork, device):
        self.stages: list[AbsorbStage] = []
        self.uniform = False
        self.final_n: int | None = None
        certs = [_CertificateTables(c, None, device) for c in net.reduction_algebra]
        n = len(net.event_support.factor.kernel)
        for cert in certs:
            if cert.dim != n:
                return  # stage walk mismatch: keep uniform=False (CPU fallback)
            # parity uniformity is verified per lane in apply() (the transported
            # quotient parity must equal the compiled pattern); the recorded
            # stage sequence is valid for exactly those lanes.
            self.stages.append(AbsorbStage(cert, device))
            n = len(self.stages[-1].sched.keep)
        if not self.stages:
            return
        self.final_n = n
        self.uniform = True

    def apply(self, working_linear, working_upper, constant, power):
        """Batched absorb: returns (zero, linear, upper_static_list, constant,
        power, final_n, ok).  Per-lane parity/toggle checks gate the fast path;
        failing lanes are marked not-ok (caller falls them back)."""
        linear = working_linear
        upper = working_upper
        const = constant
        pow_ = power
        B = linear.shape[0]
        device = linear.device
        ok = torch.ones(B, dtype=torch.bool, device=device)
        zero = torch.zeros(B, dtype=torch.bool, device=device)
        for stage in self.stages:
            cert = stage.cert
            # even-path transport of the stage certificate onto the working tensor
            q_linear = (cert.quotient_linear.unsqueeze(0) + linear - cert.cert_linear.unsqueeze(0)) & 3
            q_upper = cert.quotient_upper.unsqueeze(0) ^ upper ^ cert.cert_upper.unsqueeze(0)
            lane_ok = (
                (q_upper == cert.quotient_upper.unsqueeze(0)).all(dim=2).all(dim=1)
                & (((q_linear & 1) == (cert.quotient_linear & 1).unsqueeze(0)).all(dim=1))
            )
            ok = ok & lane_ok
            z, _, pow_, ph_, lin_keep = stage.sched.evaluate(None, q_linear, pow_, const)
            zero = zero | z
            const = ph_
            linear = lin_keep
            upper = stage.sched.output_upper(device)
        return zero, linear, upper, const, pow_, ok



# --------------------------------------------------------------------------------------
# Z[omega] batch arithmetic
# --------------------------------------------------------------------------------------
def _omega_batch(phase: torch.Tensor, power_sqrt2: torch.Tensor):
    B = phase.shape[0]
    device = phase.device
    ph = ((phase % 8) + 8) % 8
    coeffs = torch.zeros((B, 4), dtype=torch.int64, device=device)
    idx = (ph % 4).long()
    sign = torch.where(ph < 4, 1, -1)
    coeffs.scatter_(1, idx.unsqueeze(1), sign.unsqueeze(1))
    power = (power_sqrt2 - (power_sqrt2 & 1)) // 2
    odd = (power_sqrt2 & 1) != 0
    if bool(odd.any()):
        sel = odd.unsqueeze(1)
        s = torch.tensor([0, 1, 0, -1], dtype=torch.int64, device=device).unsqueeze(0).expand(B, 4)
        prod = torch.zeros((B, 4), dtype=torch.int64, device=device)
        for i in range(4):
            for j in range(4):
                t = coeffs[:, i] * s[:, j]
                if i + j >= 4:
                    t = -t
                prod[:, (i + j) % 4] += t
        coeffs = torch.where(sel, prod, coeffs)
    return coeffs, power


def _scalar_mul_batch(a: torch.Tensor, a_pow: torch.Tensor, b: torch.Tensor, b_pow: torch.Tensor):
    B = a.shape[0]
    prod = torch.zeros((B, 4), dtype=torch.int64, device=a.device)
    for i in range(4):
        for j in range(4):
            t = a[:, i] * b[:, j]
            if i + j >= 4:
                t = -t
            prod[:, (i + j) % 4] += t
    return prod, a_pow + b_pow


def scalar_to_tensors(s: Scalar, B: int, device):
    c = torch.tensor(s.c, dtype=torch.int64, device=device).unsqueeze(0).expand(B, 4).contiguous()
    p = torch.full((B,), s.power, dtype=torch.int64, device=device)
    return c, p


def tensors_to_scalars(c: torch.Tensor, power: torch.Tensor) -> list[Scalar]:
    out = []
    for b in range(c.shape[0]):
        cc = tuple(int(v) for v in c[b].tolist())
        pp = int(power[b].item())
        for v in cc:
            if abs(v) >= (1 << 40):
                raise OverflowError(f"Z[omega] coefficient |{v}| >= 2^40 (int64 fast path unsafe)")
        out.append(Scalar(cc, pp))
    return out


# --------------------------------------------------------------------------------------
# the batched 12-query driver (moments + acceptance + fidelity)
# --------------------------------------------------------------------------------------
def evaluate_network_batch(
    kernel: NetworkKernel,
    frames: list[Frame],
    outcomes_list: list[list[int]],
    exponents: list[int],
    common_list: list | None,
    device="cuda",
    reference_only: bool = False,
    frame_tensors=None,
    outcomes_tensor=None,
    common_tensor=None,
) -> tuple[list[Scalar], dict]:
    """Evaluate one network for a batch of shots; per-lane CPU fallback.

    ``reference_only`` selects the acceptance/fidelity fixed path when the
    network has a fixed certificate; otherwise the moment reduce+expand path.
    ``frame_tensors``/``outcomes_tensor``/``common_tensor`` = pre-built device
    buffers for the whole batch (built once by the engine and shared across
    the 12 networks; sliced per chunk here).
    """
    net = kernel.net
    B = len(frames)
    fallback = {"gpu_lanes": 0, "cpu_lanes": 0, "reason": ""}
    if B == 0:
        return [], fallback
    # CPU reference path for lanes the batched kernels cannot cover.
    def cpu_lane(b: int) -> Scalar:
        frame = frames[b]
        common = None
        if common_list is not None and common_list[b] is not None:
            from .mgnetwork import ReferenceTransform

            common = ReferenceTransform(list(common_list[b]))
        result = net.evaluate(
            frame, exponents, outcomes_list[b], False, reference_only=reference_only, common=common
        )
        return cpu_boundary_sum(result.terms, [], [])

    # memory-budget chunking: per-lane packed uppers dominate
    words_r = max((kernel.n_restricted + 63) // 64, 1)
    per_lane_bytes = max(kernel.n_restricted * words_r * 8 * 3, 1)
    chunk = max(1, min(MAX_CHUNK, WORDS_BUDGET_BYTES // per_lane_bytes))
    all_coeffs = []
    all_powers = []
    all_ok: list[bool] = []
    fallback["reason"] = ""
    bailed = False
    exps = torch.tensor(exponents, dtype=torch.int64, device=device)
    if frame_tensors is not None:
        # a network may address physical bits beyond the engine frame width
        # (unset frame bits are 0 by Bits semantics): zero-pad, never truncate
        need = net.physical + kernel.magic_count
        have = frame_tensors[0].shape[1]
        if have < need:
            pad = need - have
            frame_tensors = (
                torch.nn.functional.pad(frame_tensors[0], (0, pad)),
                torch.nn.functional.pad(frame_tensors[1], (0, pad)),
            )
    for start in range(0, B, chunk):
        stop = min(B, start + chunk)
        try:
            if frame_tensors is not None:
                # pre-built full-width buffers (engine builds them once per
                # batch, shared by all networks: the per-bit fill loop below
                # dominated the query-layer time when repeated per network)
                frame_x = frame_tensors[0][start:stop]
                frame_z = frame_tensors[1][start:stop]
            else:
                # width covers the magic slots: the reduce magic loop reads the
                # frame X/Z bits at physical+j (exponent sign flip / +4, query_compiler.hpp)
                width = net.physical + kernel.magic_count
                frame_x = torch.zeros((stop - start, width), dtype=torch.float32, device=device)
                frame_z = torch.zeros((stop - start, width), dtype=torch.float32, device=device)
                for b, f in enumerate(frames[start:stop]):
                    for j in f.x.indices():
                        if j < width:
                            frame_x[b, j] = 1.0
                    for j in f.z.indices():
                        if j < width:
                            frame_z[b, j] = 1.0
            if outcomes_tensor is not None:
                outcomes = outcomes_tensor[start:stop]
            else:
                outcomes = torch.tensor(outcomes_list[start:stop], dtype=torch.int64, device=device)
            common_exp = None
            if common_tensor is not None:
                common_exp = common_tensor[start:stop]
            elif common_list is not None:
                common_exp = torch.tensor(common_list[start:stop], dtype=torch.int64, device=device)
            if reference_only:
                cert = kernel.fixed
                if cert is None or kernel.n_keep:
                    raise _Fallback("no fixed certificate or keep rows present")
                fields, ok = _evaluate_fixed_batch(kernel, cert, frame_x, frame_z, outcomes, exps, common_exp)
            else:
                fields, ok = _evaluate_moment_batch(kernel, frame_x, frame_z, outcomes, exps, common_exp)
            all_coeffs.append(fields["coeffs"].cpu())
            all_powers.append(fields["powers"].cpu())
            all_ok.extend(bool(v) for v in ok.cpu().tolist())
        except _Fallback as e:
            bailed = True
            fallback["reason"] = str(e)
            break
    if bailed:
        fallback["cpu_lanes"] = B
        return [cpu_lane(b) for b in range(B)], fallback
    coeffs = torch.cat(all_coeffs, dim=0)
    powers = torch.cat(all_powers, dim=0)
    scalars = tensors_to_scalars(coeffs, powers)
    for b in range(B):
        if not all_ok[b]:
            scalars[b] = cpu_lane(b)
            fallback["cpu_lanes"] += 1
        else:
            fallback["gpu_lanes"] += 1
    return scalars, fallback


class _Fallback(Exception):
    pass


def _evaluate_moment_batch(kernel: NetworkKernel, frame_x, frame_z, outcomes, exps, common_exp):
    """moment path: reduce (GPU) -> absorb (per-lane CPU) -> transport ->
    phase_states contraction -> boundary_sum empty (Gaussian steps)."""
    cert = kernel.joint
    if cert is None:
        raise _Fallback("no joint certificate")
    if kernel.n_keep:
        raise _Fallback("keep rows not supported by the batched moment path")
    fields = kernel.reduce_batch(frame_x, frame_z, outcomes, exps, common_exp)
    B = fields["linear"].shape[0]
    device = kernel.device
    net = kernel.net
    consistent = fields["consistent"]
    ok = consistent.clone()
    # lanes whose final value is the zero scalar, resolved entirely on the GPU:
    # (a) an inconsistent event rhs zeroes the reduce (query_compiler.hpp:236-238)
    #     -- the query is exactly 0, no reference round-trip needed;
    resolved_zero = ~consistent
    abs_linear = torch.zeros((B, cert.dim), dtype=torch.int64, device=device)
    abs_upper = torch.zeros((B, cert.dim, cert.words_c), dtype=torch.int64, device=device)
    abs_constant = torch.zeros(B, dtype=torch.int64, device=device)
    abs_power = torch.zeros(B, dtype=torch.int64, device=device)
    need_cpu = consistent.clone()
    # -- staged GPU absorb for parity-uniform networks; per-lane CPU otherwise
    if kernel.absorb_stages is not None and kernel.absorb_stages.uniform:
        stages = kernel.absorb_stages
        zero_a, lin_a, up_a, const_a, pow_a, ok_a = stages.apply(
            fields["linear"], fields["upper"], fields["constant"], fields["power"]
        )
        # lanes passing the staged parity/uniformity gates replay the recorded
        # stage walk (native-identical certificates): (b) a staged contract zero
        # is the absorbed zero tensor -- the query value is exactly 0;
        # (c) otherwise the staged absorb output feeds the batched pipeline.
        staged_ok = ok_a & (stages.final_n == cert.dim) & consistent
        resolved_zero = resolved_zero | (staged_ok & zero_a)
        fit = staged_ok & (~zero_a)
        abs_linear = torch.where(fit.unsqueeze(1), lin_a, abs_linear)
        abs_upper = torch.where(fit.unsqueeze(1).unsqueeze(2), up_a, abs_upper)
        abs_constant = torch.where(fit, const_a % 8, abs_constant)
        abs_power = torch.where(fit, pow_a, abs_power)
        need_cpu = (~staged_ok) & consistent
    if bool(need_cpu.any()):
        linear_np = fields["linear"].cpu().numpy()
        upper_np = fields["upper"].cpu().numpy()
        constant_np = fields["constant"].cpu().numpy()
        power_np = fields["power"].cpu().numpy()
        idx = torch.nonzero(need_cpu).flatten().tolist()
        for b in idx:
            t = PhaseTensor()
            t.n = kernel.n_restricted
            t.linear = [int(v) for v in linear_np[b]]
            t.upper = [_unpack_row(v) for v in upper_np[b]]
            t.terms = [(Bits(a), c) for a, c in net.fixed_phase]
            t.constant = int(constant_np[b])
            t.power = int(power_np[b])
            t.boundary = []
            t.output_count = 0
            try:
                ta = net.runtime_absorb(t)
            except Exception:
                ta = None
            if ta is not None and not ta.zero and ta.n == cert.dim:
                abs_linear[b] = torch.tensor(ta.linear, dtype=torch.int64, device=device)
                abs_upper[b] = _packed(ta.upper, cert.words_c, device)
                abs_constant[b] = ta.constant
                abs_power[b] = ta.power
                ok[b] = True
            else:
                ok[b] = False
    # zero-valued absorbed tensors are legal (rank-0 identities); no dim gate
    transported = {
        "linear": (cert.quotient_linear.unsqueeze(0) + abs_linear - cert.cert_linear.unsqueeze(0)) & 3,
        "upper": cert.quotient_upper.unsqueeze(0) ^ abs_upper ^ cert.cert_upper.unsqueeze(0),
        "constant": abs_constant % 8,
        "power": abs_power,
    }
    ps, ok2 = kernel.phase_states_batch(cert, transported, None)
    if ps is None:
        raise _Fallback("phase_states contraction path unavailable")
    ok = ok & ok2
    ref_terms, sched = _reference_geometry(kernel, cert)
    if sched is None:
        raise _Fallback("phase_states produced != 1 term at the reference point")
    ref_ket = ref_terms[0][1]
    zero, _, power1, phase1, lin_keep = cert.steps.evaluate(None, ps["linear"], ps["power"], ps["constant"])
    if lin_keep.shape[1] != sched.n:
        raise _Fallback("phase_states keep != reference term columns")
    # a contraction zero on a lane that passed the pullback gates empties the
    # term list: the query value is exactly the zero scalar (no reference
    # round-trip needed)
    resolved_zero = resolved_zero | (ok2 & zero)
    upper_static = _packed(ref_ket.upper, (len(ref_ket.upper) + 63) // 64 or 1, device)
    coeffs, powers, gok = kernel.boundary_sum_empty_batch(
        sched, lin_keep, upper_static, power1, phase1, cert.entries[0].coefficient if cert.entries else None
    )
    ok = (ok & gok) | resolved_zero
    zero_coeffs = torch.zeros((B, 4), dtype=torch.int64, device=device)
    zero_pow = torch.zeros(B, dtype=torch.int64, device=device)
    coeffs = torch.where(resolved_zero.unsqueeze(1), zero_coeffs,
                         torch.where(ok.unsqueeze(1), coeffs, zero_coeffs))
    powers = torch.where(resolved_zero, zero_pow, torch.where(ok, powers, zero_pow))
    return {"coeffs": coeffs, "powers": powers}, ok


def _unpack_row(words) -> "Bits":
    import numpy as _np

    if not isinstance(words, _np.ndarray):
        words = _np.atleast_1d(words)
    return Bits(words.astype(_np.uint64))


class _PulledForm:
    """Host holder for one lane's pulled (linear, upper) — restrict_q result or
    the static fast-path pulled form; only .linear/.upper are consumed."""

    __slots__ = ("linear", "upper")

    def __init__(self, linear, upper):
        self.linear = linear
        self.upper = upper


def _restrict_parts(q_lin, q_upp, plan):
    from .mgalgebra import restrict_q
    from .mgbits import Bits

    p = restrict_q(q_lin, q_upp, Bits(0), plan.change)
    return list(p.linear), list(p.upper)


def _evaluate_fixed_batch(kernel: NetworkKernel, cert: _CertificateTables, frame_x, frame_z, outcomes, exps, common_exp):
    """evaluate_fixed batched (query_compiler.hpp:285-343) over the restricted
    dimension; the certificate must live on that same dimension."""
    if kernel.n_keep:
        raise _Fallback("keep rows not supported by the batched fixed path")
    if cert.dim != kernel.n_restricted:
        raise _Fallback("fixed certificate dimension != restricted dimension")
    B = frame_x.shape[0]
    device = kernel.device
    net = kernel.net
    fx = frame_x[:, : net.physical]  # magic columns excluded from event parities
    fz = frame_z[:, : net.physical]
    parity_events = (fx @ kernel.event_rows_physical.t()) % 2.0
    rhs = (outcomes ^ kernel.ref_outcome_bits.unsqueeze(0) ^ parity_events.to(torch.int64)) & 1
    rhs_f = rhs.to(torch.float32)
    if kernel.zeros_rows.shape[0]:
        consistent = (((kernel.zeros_rows @ rhs_f.t()).t() % 2.0) < 0.5).all(dim=1)
    else:
        consistent = torch.ones(B, dtype=torch.bool, device=device)
    shift = (rhs_f @ kernel.S) % 2.0
    linear = (cert.quotient_linear.unsqueeze(0) + 2 * ((shift @ kernel.event_polar.t()) % 2.0).to(torch.int64)) & 3
    lin_sum = shift @ kernel.traced_linear
    if kernel.qv_ju.numel():
        qv = (shift[:, kernel.qv_ju] * shift[:, kernel.qv_ku]).sum(dim=1)
    else:
        qv = torch.zeros(B, dtype=torch.float32, device=device)
    pauli = ((fz @ kernel.spec_x.t()) % 2.0 + (fx @ kernel.spec_z.t()) % 2.0) % 2.0
    constant = (
        kernel.restricted_constant
        + kernel.phase_constant
        + 2 * lin_sum.to(torch.int64)
        + 4 * (qv.to(torch.int64) & 1)
        + 4 * pauli.to(torch.int64)
    ) % 8
    power = torch.full((B,), kernel.restricted_power, dtype=torch.int64, device=device)
    const_extra = torch.zeros(B, dtype=torch.int64, device=device)
    coeff_lists: list[list[torch.Tensor]] = []
    for j in range(kernel.magic_count):
        if net.physical + j < frame_x.shape[1]:
            xbit = frame_x[:, net.physical + j].to(torch.int64)
            zbit = frame_z[:, net.physical + j].to(torch.int64)
        else:
            xbit = torch.zeros(B, dtype=torch.int64, device=device)
            zbit = torch.zeros(B, dtype=torch.int64, device=device)
        if common_exp is not None:
            actual = common_exp[:, j]
        else:
            actual = (torch.where(xbit > 0, -exps[j], exps[j]) + 4 * zbit) % 8
        reference = kernel.reference_exponents_l[j]
        before_bra = kernel.bra_offsets_l[j]
        before_ket = kernel.ket_offsets_l[j]
        shift_bra = ((shift @ kernel.bra_magic[j].unsqueeze(1)) % 2.0).squeeze(1).to(torch.int64) & 1
        shift_ket = ((shift @ kernel.ket_magic[j].unsqueeze(1)) % 2.0).squeeze(1).to(torch.int64) & 1
        after_bra = before_bra ^ shift_bra
        after_ket = before_ket ^ shift_ket
        bra = (
            -(actual * torch.where(after_bra > 0, -1, 1) - reference * (-1 if before_bra else 1))
        ) % 8
        ket = (
            actual * torch.where(after_ket > 0, -1, 1) - reference * (-1 if before_ket else 1)
        ) % 8
        const_extra = (
            const_extra
            - (actual * after_bra - reference * before_bra)
            + (actual * after_ket - reference * before_ket)
        )
        if kernel.merged_rows[j]:
            coeff_lists.append([(bra + ket) % 8])
        else:
            coeff_lists.append([bra, ket])
    upper = cert.quotient_upper.unsqueeze(0).expand(B, kernel.n_restricted, kernel.words_r).contiguous()
    for j in range(kernel.magic_count):
        for (which, inc), c in zip(kernel.incr[j], coeff_lists[j]):
            c4 = (c % 8) // 2
            if inc.indices:
                # branchless masked application (c4 in [0,3]; a zero adds
                # nothing) -- an `if odd.any()` branch would force a device sync
                # per magic slot
                linear[:, inc.idx_t] = (linear[:, inc.idx_t] + c4.clamp(0, 3).unsqueeze(1)) & 3
                mask = ((c4 & 1) != 0).unsqueeze(1).unsqueeze(2)
                upper[:, inc.idx_t, :] ^= mask * inc.above.unsqueeze(0)
    constant = (constant + const_extra) % 8
    fields = {"linear": linear, "upper": upper, "constant": constant, "power": power}
    ps, ok = kernel.phase_states_batch(cert, fields, None)
    if ps is None:
        raise _Fallback("phase_states contraction path unavailable (fixed)")
    ref_terms, sched = _reference_geometry(kernel, cert)
    if sched is None:
        raise _Fallback("fixed path reference terms != 1")
    ref_ket = ref_terms[0][1]
    zero, _, power1, phase1, lin_keep = cert.steps.evaluate(None, ps["linear"], ps["power"], ps["constant"])
    if lin_keep.shape[1] != sched.n:
        raise _Fallback("phase_states keep != reference term columns (fixed)")
    # GPU-resolved zero lanes: an inconsistent event rhs (reduce zero,
    # query_compiler.hpp:236-238) or a contraction zero empties the term list
    # -- the query value is exactly the zero scalar, no reference round-trip.
    resolved_zero = (~consistent) | (ok & zero)
    upper_static = _packed(ref_ket.upper, max((len(ref_ket.upper) + 63) // 64, 1), device)
    coeffs, powers, gok = kernel.boundary_sum_empty_batch(
        sched, lin_keep, upper_static, power1, phase1, cert.entries[0].coefficient if cert.entries else None
    )
    ok = (ok & gok) | resolved_zero

    # ---- dynamic lanes: lanes the static pipeline cannot finish —
    # magic increments with odd c4 toggle q.upper / odd linear (native pullback
    # leaves the fast path for restrict_q), or the pulled parity fails the
    # recorded steps check (native rebuilds the contraction either way).  The
    # pulled structure is one of a few distinct forms (34 on the real capture)
    # — rebuild one StepSchedule per structure (cached), evaluate batched.
    upper_eq = (upper == cert.quotient_upper.unsqueeze(0)).all(dim=2).all(dim=1)
    delta_lin = (linear - cert.quotient_linear.unsqueeze(0)) % 4
    even_lin = ((delta_lin & 1) == 0).all(dim=1)
    dyn = consistent & ~((ok & gok) | resolved_zero)
    if bool(dyn.any()):
        lanes = torch.nonzero(dyn).flatten().tolist()
        lin_np = linear.detach().cpu().numpy()
        upp_np = upper.detach().cpu().numpy()
        const_np = constant.detach().cpu().numpy()
        power_np = power.detach().cpu().numpy()
        ok_np = ok.detach().cpu().numpy()
        co_np = coeffs.detach().cpu().numpy()
        po_np = powers.detach().cpu().numpy()
        coeff_entry = cert.entries[0].coefficient if cert.entries else None
        from .mgbits import Bits

        plan = cert.cert.reference.contraction
        pulled_ref_upper = plan.pulled_reference.upper
        ps_lin_np = ps["linear"].detach().cpu().numpy()
        upper_eq_np = upper_eq.detach().cpu().numpy()
        even_np = even_lin.detach().cpu().numpy()
        groups: dict = {}
        pulled_host: dict = {}
        for b in lanes:
            if upper_eq_np[b] and even_np[b]:
                # static pullback form: the fast-path pulled linear (already
                # computed) on the pulled-reference upper — native rebuilds the
                # contraction on exactly this quadratic when the parity check
                # fails (mgphase phase_states: matches -> CliffordContraction)
                pulled = _PulledForm([int(v) % 4 for v in ps_lin_np[b]], pulled_ref_upper)
            else:
                q_lin = [int(v) for v in lin_np[b]]
                q_upp = [Bits(upp_np[b, j].astype("<u8")) for j in range(kernel.n_restricted)]
                pulled = _PulledForm(*_restrict_parts(q_lin, q_upp, plan))
            key = (
                bytes(int(v) & 1 for v in pulled.linear),
                b"".join(u.w.tobytes() for u in pulled.upper),
            )
            groups.setdefault(key, []).append(b)
            pulled_host[b] = pulled
        unhandled: list[int] = []
        for key, glanes in groups.items():
            got = kernel._dyn_fixed_group(cert, pulled_host[glanes[0]])
            if got is None:
                unhandled.extend(glanes)
                continue
            sched_c, isolated, gkey = got
            import numpy as _np

            t_lin = torch.tensor(
                _np.array([pulled_host[b].linear for b in glanes], dtype=_np.int64) % 4,
                dtype=torch.int64, device=device,
            )
            t_pow = torch.tensor([int(power_np[b]) for b in glanes], dtype=torch.int64, device=device)
            t_const = torch.tensor([int(const_np[b]) for b in glanes], dtype=torch.int64, device=device)
            zero_k, _, pow1, ph1, lk = sched_c.evaluate(None, t_lin, t_pow, t_const)
            # isolated required rows (value-dependent) skip the entry -> 0
            required = (t_lin == 2) & isolated.unsqueeze(0)
            req_lane = required.any(dim=1)
            lk_np = lk.cpu().numpy()
            upper_g = sched_c.output_upper(device)
            subs: dict = {}
            for t, b in enumerate(glanes):
                subs.setdefault(bytes(int(v) & 1 for v in lk_np[t]), []).append((t, b))
            for skey, pairs in subs.items():
                sched_b = kernel._dyn_boundary_schedule(gkey, [int(v) for v in lk_np[pairs[0][0]]], sched_c.n_keep)
                if sched_b is None:
                    unhandled.extend(b for _, b in pairs)
                    continue
                rows = [t for t, _ in pairs]
                gcoeffs, gpowers, ggok = kernel.boundary_sum_empty_batch(
                    sched_b, lk[rows], upper_g, pow1[rows], ph1[rows], coeff_entry
                )
                for t, b in pairs:
                    if bool(req_lane[t]) or bool(zero_k[t]):
                        co_np[b] = 0
                        po_np[b] = 0
                        ok_np[b] = True    # empty term list: exactly zero, GPU-resolved
                    elif bool(ggok[t]):
                        co_np[b] = gcoeffs[t].cpu().numpy()
                        po_np[b] = int(gpowers[t].cpu())
                        ok_np[b] = True
                    # else: stays not-ok -> per-lane CPU reference
        coeffs = torch.from_numpy(co_np).to(device=device)
        powers = torch.from_numpy(po_np).to(device=device)
        ok = torch.from_numpy(ok_np).to(device=device)

    zero_coeffs = torch.zeros((B, 4), dtype=torch.int64, device=device)
    zero_pow = torch.zeros(B, dtype=torch.int64, device=device)
    coeffs = torch.where(resolved_zero.unsqueeze(1), zero_coeffs,
                         torch.where(ok.unsqueeze(1), coeffs, zero_coeffs))
    powers = torch.where(resolved_zero, zero_pow, torch.where(ok, powers, zero_pow))
    return {"coeffs": coeffs, "powers": powers}, ok


def _reference_geometry(kernel: "NetworkKernel", cert: _CertificateTables):
    """Reference-point terms + the compiled boundary Gaussian, cached per
    certificate: both depend only on the (frame-independent) reference point,
    and the pure-Python evaluation dominates at bench scale otherwise."""
    cached = getattr(cert, "_ref_geometry", None)
    if cached is None:
        ref_terms = _reference_terms(kernel, cert)
        sched = kernel.gaussian_schedule(0, ref_terms[0][1]) if len(ref_terms) == 1 else None
        cached = (ref_terms, sched)
        cert._ref_geometry = cached
    return cached


def _reference_terms(kernel: NetworkKernel, cert: _CertificateTables):
    """The phase_states terms at the certificate's reference point (Frame 0,
    reference outcomes) — used to compile the boundary_sum Gaussian."""
    net = kernel.net
    if cert is kernel.fixed:
        result = net.evaluate_fixed(
            cert.cert, Frame(), net.reference_exponents, net.reference_outcomes, None
        )
    else:
        result = net.evaluate(Frame(), net.reference_exponents, net.reference_outcomes)
    return result.terms
