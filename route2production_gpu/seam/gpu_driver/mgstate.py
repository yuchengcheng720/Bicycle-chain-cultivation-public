# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the files under core/magna/native/:
#   compile/plan.hpp
#   foundation/causal_knowledge.hpp
#   evaluate/reference_network.hpp
#   runtime/affine_proposal.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""S1 per-shot state derivation — CPU reference semantics.

Transcriptions feeding the 13-query replay:

* ``fault_frame``            (compile/plan.hpp:128-157, track_global_phase=False)
* ``FrameContinuation.apply``(compile/plan.hpp:100-116)
* ``CausalKnowledge``        (foundation/causal_knowledge.hpp:13-106)
* ``ReferenceCoordinates`` / ``ReferenceNetworkTable`` (evaluate/reference_network.hpp:66-210)
* ``ReferenceHistoryBoundary``(reference_network.hpp:215-301)
* ``ReferenceRecordMap``     (reference_network.hpp:305-343)
* ``SamplingNetworkPlan`` / ``SamplingNetworkSession`` (runtime/affine_proposal.hpp:63-345)
* ``contract_probability_terms`` (reference_network.hpp:6-40)

The synthetic-schedule and engine sides share this module for state derivation;
the 13-query evaluation itself is implemented twice (CPU reference in
``mgexperiment`` vs batched GPU in ``torch_engine``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .mgbits import Bits, Factor, unit, xors, transpose, parities, xor_rows_prefix
from .mgalgebra import PhaseTerms, mod4, mod8, phase_add_even, qvalue, restrict_q
from .mgcontraction import Ket, contract, CliffordContraction
from .mgnetwork import (
    BoundaryResult,
    CompiledNetwork,
    Frame,
    ReferenceTransform,
    TracePairingKernel,
    boundary_sum,
)
from .mgphase import PhaseTensor, PhaseResource, phase_states
from .mgcertificate import ResourceCertificate


# --------------------------------------------------------------------------------------
# fault transport: suffix nodes, per-stage tables, frame continuation
# --------------------------------------------------------------------------------------
@dataclass
class Location:
    index: int
    position: int


@dataclass
class SuffixEntry:
    """One fault-transport suffix node.  ``x``/``z`` are the **complete transport frames**
    (StoredFrame = {x, z, p}; plan.hpp struct Suffix) of an X / Z fault at this
    position — a Pauli fault XORs the *whole* frame (its x and z rows), not one
    row: ``Suffix.x.xor_into(frame)`` writes both components."""

    position: int
    x: Frame
    z: Frame


@dataclass
class PlanTransport:
    """The static fault-transport tables of one stage (suffix nodes and frame continuation)."""

    locations: dict[str, Location] = field(default_factory=dict)
    histories: dict[int, list[tuple[int, int]]] = field(default_factory=dict)  # wire -> [(op_index, succ)]
    suffix: dict[int, list[SuffixEntry]] = field(default_factory=dict)  # dilation wire -> entries
    feedback_constant: Frame = field(default_factory=Frame)
    protocol_frames: list[Frame] = field(default_factory=list)
    recovery_frames: list[Frame] = field(default_factory=list)
    continuation: "FrameContinuation | None" = None

    def fault_frame(self, faults: list[tuple[int, int, int]]) -> Frame:
        """``Plan::fault_frame`` with track_global_phase=False.

        ``faults`` = list of (location_index, wire, pauli_code) — the packed
        assignment faults.  Sort key: stable by location index.
        """
        ordered = sorted(range(len(faults)), key=lambda i: self.locations_index(faults[i][0]).index)
        frame = Frame()
        for i in ordered:
            location_index, wire, pauli = faults[i]
            if not pauli:
                continue
            loc = self.locations_index(location_index)
            hs = self.histories.get(wire)
            if hs is None:
                raise ValueError("fault outside wire lifetime")
            # upper_bound on op_index, then step back; successor must be >= 0
            lo, hi = 0, len(hs)
            while lo < hi:
                mid = (lo + hi) // 2
                if hs[mid][0] <= loc.index:
                    lo = mid + 1
                else:
                    hi = mid
            h = lo - 1
            if h < 0 or hs[h][1] < 0:
                raise ValueError("fault outside wire lifetime")
            ss = self.suffix[hs[h][1]]
            # lower_bound on position
            lo, hi = 0, len(ss)
            while lo < hi:
                mid = (lo + hi) // 2
                if ss[mid].position < loc.position:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == len(ss):
                raise ValueError("fault suffix missing")
            entry = ss[lo]
            # track_global_phase=False branch (plan.hpp fault_frame): the
            # suffix stores one *complete transport frame* per fault Pauli;
            # StoredFrame::xor_into XORs both frame components.
            if pauli == 1 or pauli == 3:
                frame.x ^= entry.x.x
                frame.z ^= entry.x.z
            if pauli == 2 or pauli == 3:
                frame.x ^= entry.z.x
                frame.z ^= entry.z.z
        return frame

    def locations_index(self, index: int) -> Location:
        loc = self._by_index.get(index)
        if loc is None:
            raise ValueError(f"unknown location index {index}")
        return loc

    _by_index: dict[int, Location] = field(default_factory=dict)

    def finalize(self) -> "PlanTransport":
        self._by_index = {loc.index: loc for loc in self.locations.values()}
        return self


@dataclass
class FrameContinuation:
    """Frame continuation from the engine stage to the target stage (plan.hpp:100-116).  ``x``/``z`` are per-source-generator transport
    frames (StoredFrame = {x, z, p}); ``apply`` XORs both components."""

    source_physical: int = 0
    source_magic: int = 0
    target_physical: int = 0
    x: list[Frame] = field(default_factory=list)
    z: list[Frame] = field(default_factory=list)

    def apply(self, source: Frame) -> Frame:
        out = Frame()
        for j in source.x.indices():
            if j < len(self.x):
                out.x ^= self.x[j].x
                out.z ^= self.x[j].z
        for j in source.z.indices():
            if j < len(self.z):
                out.x ^= self.z[j].x
                out.z ^= self.z[j].z
        for j in range(self.source_magic):
            if source.x.bit(self.source_physical + j):
                out.x.flip(self.target_physical + j)
            if source.z.bit(self.source_physical + j):
                out.z.flip(self.target_physical + j)
        return out


# --------------------------------------------------------------------------------------
# causal knowledge (echelon over observed parities)
# --------------------------------------------------------------------------------------
NO_PIVOT = -1


class CausalKnowledge:
    """magna ``CausalKnowledge`` (causal_knowledge.hpp:13-106)."""

    def __init__(self):
        self.rows: list[Bits] = []
        self.values: list[int] = []
        self.pivots: list[int] = []
        self.basis: list[tuple[Bits, int]] = []

    def reduce(self, mask: Bits, bit: int = 0) -> tuple[Bits, int]:
        w = [int(v) for v in mask.w]
        while w:
            pivot = 64 * (len(w) - 1) + (w[-1].bit_length() - 1)
            if pivot >= len(self.pivots) or self.pivots[pivot] == NO_PIVOT:
                break
            row, value = self.basis[self.pivots[pivot]]
            n = max(len(w), row.w.size)
            if len(w) < n:
                w = w + [0] * (n - len(w))
            for i in range(row.w.size):
                w[i] ^= int(row.w[i])
            bit ^= value
            while w and not w[-1]:
                w.pop()
        return Bits(np_from_list(w)), bit

    def insert(self, mask: Bits, bit: int = 0) -> tuple[bool, int]:
        residual, value = self.reduce(mask, bit)
        if residual.empty():
            return False, value
        pivot = residual.size() - 1
        if pivot >= len(self.pivots):
            self.pivots.extend([NO_PIVOT] * (pivot + 1 - len(self.pivots)))
        self.pivots[pivot] = len(self.basis)
        self.basis.append((residual, value))
        return True, value

    def request(self, expressions: list[tuple[Bits, int]]):
        pending: list[Bits] = []
        outputs: list[tuple[int | None, int]] = []
        for mask, offset in expressions:
            residual, known = self.reduce(mask)
            if residual.empty():
                outputs.append((None, offset ^ known))
                continue
            index = None
            for j, p in enumerate(pending):
                if p == residual:
                    index = j
                    break
            if index is None:
                index = len(pending)
                pending.append(residual)
            outputs.append((index, offset ^ known))
        return CausalRequest(pending, outputs)

    def observe(self, request: "CausalRequest", word: Bits) -> list[int]:
        if word.size() > len(request.pending):
            raise ValueError("sampled word outside requested labels")
        for j in range(len(request.pending)):
            mask = request.pending[j]
            bit = word.bit(j)
            added, value = self.insert(mask, bit)
            if added:
                self.rows.append(mask)
                self.values.append(bit)
            elif value:
                raise RuntimeError("sampled parities violate an existing linear relation")
        result = []
        for index, bit in request.outputs:
            result.append(bit ^ (word.bit(index) if index is not None else 0))
        return result


def np_from_list(w: list[int]) -> "np.ndarray":  # noqa: F821
    import numpy as np

    return np.array(w, dtype=np.uint64)


@dataclass
class CausalRequest:
    pending: list[Bits]
    outputs: list[tuple[int | None, int]]


# --------------------------------------------------------------------------------------
# reference network tables: coordinates and per-network certificate tables
# --------------------------------------------------------------------------------------
class ReferenceCoordinates:
    """magna ``ReferenceCoordinates`` (reference_network.hpp:66-81)."""

    def __init__(self, rows: list[Bits], width: int):
        self.basis = [Bits(r) for r in rows]
        factor = Factor(transpose(self.basis, width), len(self.basis))
        forms: list[Bits] = [Bits(0) for _ in range(len(self.basis))]
        for j in sorted(factor.pivots):
            r, t = factor.pivots[j]
            forms[j] = t ^ _xors_list(forms, r)
        self.images = transpose(forms, width)

    def __call__(self, row: Bits) -> Bits | None:
        if row.size() > len(self.images):
            return None
        coordinates = xors(self.images, row)
        # membership check: xors(basis, coordinates) == row
        if xors(self.basis, coordinates) != row:
            return None
        return coordinates


def _xors_list(forms: list[Bits], mask: Bits) -> Bits:
    r = Bits(0)
    for j in mask.indices():
        r ^= forms[j]
    return r


@dataclass
class ReferenceBoundaryState:
    keep: list[Bits] = field(default_factory=list)
    events: list[Bits] = field(default_factory=list)
    outcomes: list[int] = field(default_factory=list)
    offset: Bits = field(default_factory=Bits)
    zero: bool = False


class ReferenceNetworkTable:
    """magna ``ReferenceNetwork`` (reference_network.hpp:82-210) as static tables
    plus the per-shot query/projection logic."""

    def __init__(
        self,
        reference: CompiledNetwork,
        labels_basis: list[Bits],
        closed: list[Bits],
        selection: list[int],
        capped_history: int,
        physical: int,
    ):
        self.reference = reference
        self.labels = ReferenceCoordinates(labels_basis, physical)
        self.closed = [Bits(c) for c in closed]
        self.selection = list(selection)
        self.capped_history = capped_history
        self.closed_images = transpose(self.closed, physical)

    def coordinates(self, rows: list[Bits]) -> list[Bits]:
        out = []
        for row in rows:
            value = self.labels(row)
            if value is None:
                raise ValueError("query is outside the compiled reference network labels")
            out.append(value)
        return out

    def closed_values(self, frame: Frame, virtual_sector: Bits) -> Bits:
        out = virtual_sector.low(len(self.closed))
        out = xor_rows_prefix(out, self.closed_images, frame.x, len(self.closed_images))
        return out

    def project_coordinates(
        self, keep: list[Bits], events: list[Bits], outcomes: list[int], actual_closed: Bits
    ) -> ReferenceBoundaryState:
        """magna ``project_coordinates`` (reference_network.hpp:129-150)."""
        out = ReferenceBoundaryState()
        out.offset = parities(keep, actual_closed)
        out.keep = [row.rshift(len(self.closed)) for row in keep]
        for j in range(len(events)):
            bit = outcomes[j] ^ events[j].parity_and(actual_closed)
            row = events[j].rshift(len(self.closed))
            if row.empty():
                if bit:
                    out.zero = True
                    return out
            else:
                out.events.append(row)
                out.outcomes.append(bit)
        return out


class ReferenceRecordMap:
    """magna ``ReferenceRecordMap`` (reference_network.hpp:305-343)."""

    def __init__(self, parent: ReferenceNetworkTable, physical: list[int]):
        self.parent = parent
        self.physical = list(physical)

    def __call__(self, masks: list[Bits]) -> list[Bits]:
        images = self.parent.labels.images
        out = []
        for mask in masks:
            value = Bits(0)
            for index in mask.indices():
                if index >= len(self.physical):
                    raise ValueError("mask outside vector")
                row = images[self.physical[index]]
                if value.w.size < row.w.size:
                    value = Bits(np_concat(value.w, row.w.size))
                value ^= row
            out.append(value)
        return out

    def affine_values(self, masks: list[Bits], rows: list[Bits], closed: int, frame: Frame, sector: Bits):
        for row in rows:
            if row.size() > closed:
                return None
        out = Bits(0)
        for j in range(len(masks)):
            value = rows[j].parity_and(sector)
            for bit in masks[j].indices():
                value ^= frame.x.bit(self.physical[bit])
            if value:
                out.set(j)
        return out


def np_concat(w, size: int):
    import numpy as np

    if len(w) >= size:
        return w
    return np.concatenate([w, np.zeros(size - len(w), dtype=np.uint64)])


# --------------------------------------------------------------------------------------
# committed echelon (ReferenceHistoryBoundary)
# --------------------------------------------------------------------------------------
ABSENT = -1


class ReferenceHistoryBoundary:
    """magna ``ReferenceHistoryBoundary`` (reference_network.hpp:215-301)."""

    def __init__(self, parent: ReferenceNetworkTable, sector: Bits):
        self.parent = parent
        self.boundary = ReferenceBoundaryState()
        self.actual_closed = sector.low(len(parent.closed))
        self.previous_x = Bits(0)
        self.closed_parts: list[Bits] = []
        self.pivots: list[int] = []
        self.open_slots: list[int] = []
        self.rhs: list[int] = []
        self.closed_incidence: list[list[int]] = [[] for _ in range(len(parent.closed))]
        self.physical_incidence: list[list[int]] = [[] for _ in range(len(parent.closed_images))]
        self.contradictions = 0
        self.appended_rows = 0
        self.rhs_updates = 0

    def toggle(self, index: int) -> None:
        slot = self.open_slots[index]
        if slot == ABSENT:
            if self.rhs[index]:
                self.contradictions -= 1
            else:
                self.contradictions += 1
        else:
            self.boundary.outcomes[slot] ^= 1
        self.rhs[index] ^= 1
        self.rhs_updates += 1

    def synchronize(self, frame: Frame) -> None:
        if frame.x == self.previous_x:
            return
        delta = frame.x ^ self.previous_x
        closed_delta = Bits(0)
        closed_delta = xor_rows_prefix(closed_delta, self.parent.closed_images, delta, len(self.parent.closed_images))
        self.actual_closed ^= closed_delta
        for bit in closed_delta.indices():
            for index in self.closed_incidence[bit]:
                self.toggle(index)
        for bit in delta.indices():
            if bit < len(self.physical_incidence):
                for index in self.physical_incidence[bit]:
                    self.toggle(index)
        self.previous_x = frame.x
        self.boundary.zero = self.contradictions != 0

    def value(self, coordinates: Bits) -> int:
        result = coordinates.parity_and(self.actual_closed)
        row = coordinates.rshift(len(self.parent.closed))
        while not row.empty():
            pivot = row.size() - 1
            if pivot >= len(self.pivots) or self.pivots[pivot] == ABSENT:
                raise ValueError("terminal reference requires the complete causal history")
            slot = self.pivots[pivot]
            row ^= self.boundary.events[slot]
            result ^= self.boundary.outcomes[slot]
        return result

    def append(self, coordinates: Bits, outcome: int, physical: Bits | None = None) -> None:
        self.appended_rows += 1
        row = coordinates.rshift(len(self.parent.closed))
        value = outcome ^ coordinates.parity_and(self.actual_closed)
        direct = row.empty() and physical is not None
        closed = Bits(0) if direct else coordinates.low(len(self.parent.closed))
        while not row.empty():
            pivot = row.size() - 1
            if pivot >= len(self.pivots) or self.pivots[pivot] == ABSENT:
                break
            slot = self.pivots[pivot]
            row ^= self.boundary.events[slot]
            closed ^= self.closed_parts[slot]
            value ^= self.boundary.outcomes[slot]
        index = len(self.rhs)
        self.rhs.append(value)
        if row.empty():
            self.open_slots.append(ABSENT)
            self.contradictions += value
        else:
            pivot = row.size() - 1
            if pivot >= len(self.pivots):
                self.pivots.extend([ABSENT] * (pivot + 1 - len(self.pivots)))
            slot = len(self.boundary.events)
            self.pivots[pivot] = slot
            self.open_slots.append(slot)
            self.boundary.events.append(row)
            self.boundary.outcomes.append(value)
            self.closed_parts.append(closed)
        if direct:
            for bit in physical.indices():
                self.physical_incidence[bit].append(index)
        else:
            for bit in closed.indices():
                self.closed_incidence[bit].append(index)
        self.boundary.zero = self.contradictions != 0


# --------------------------------------------------------------------------------------
# sampling session: sampling-network plan and per-shot session state
# --------------------------------------------------------------------------------------
class SamplingNetworkPlan:
    """magna ``SamplingNetworkPlan`` (affine_proposal.hpp:63-91)."""

    def __init__(self, parent: ReferenceNetworkTable):
        self.parent = parent
        n = parent.reference
        self.certificate: ResourceCertificate | None = n.fixed_certificate()
        self.contraction = None
        self.sector_signs: list[Bits] = []
        self.bra_phase: list[Bits] = []
        self.ket_phase: list[Bits] = []
        if self.certificate is not None:
            if not self.certificate.reference.quotient.axes and self.certificate.term_bound() == 1:
                self.contraction = self.certificate.reference.contraction
            if self.contraction is not None:
                from .mgbits import xors as _xors
                from .mgbits import transpose as _transpose

                dual = _transpose(self.contraction.change, self.contraction.dimension)
                self.sector_signs = [_xors(n.maps.event_polar, axis) for axis in self.contraction.change]
                for j in range(len(n.magic)):
                    self.bra_phase.append(_xors(dual, n.maps.bra_reduced[j]))
                    self.ket_phase.append(_xors(dual, n.maps.ket_reduced[j]))
            else:
                self.sector_signs = [Bits(r) for r in n.maps.event_polar]
                self.bra_phase = [Bits(r) for r in n.maps.bra_reduced]
                self.ket_phase = [Bits(r) for r in n.maps.ket_reduced]


class SamplingNetworkSession:
    """magna ``SamplingNetworkSession`` (affine_proposal.hpp:92-345) — the fields
    consumed by the 13-query replay (init / update_common / update / weighted /
    mass_committed).  The support/expanded paths used during causal sampling are
    not replayed (the snapshot supplies the sampled words)."""

    def __init__(self, prepared: SamplingNetworkPlan, plan_magic: list[int], sector: Bits):
        self.prepared = prepared
        self.plan_magic = list(plan_magic)
        self.committed = ReferenceHistoryBoundary(prepared.parent, sector)
        self.common = ReferenceTransform(list(plan_magic))
        self.quadratic = None  # Quadratic
        self.base = Bits(0)
        self.bra_after = Bits(0)
        self.ket_after = Bits(0)
        self.previous = Frame()
        self.common_previous = Frame()
        self.constant = 0
        self.elimination: CliffordContraction | None = None
        self.changed_elimination: CliffordContraction | None = None
        self.tensor = PhaseTensor()
        self.resource: PhaseResource | None = None
        self.zero = False
        self.geometry_updates = 0
        self.geometry_reuses = 0
        n = prepared.parent.reference
        rhs = Bits(0)
        for j in range(sector.size()):
            if sector.bit(j):
                rhs.set(j)
        for j in range(len(n.reference_outcomes)):
            if n.reference_outcomes[j]:
                rhs.flip(j)
        if not n.event_support.factor.consistent(rhs):
            self.zero = True
            return
        shift = n.event_support.factor.solve(rhs)
        if prepared.certificate is None:
            return
        if prepared.contraction is not None:
            from .mgalgebra import Quadratic

            self.quadratic = prepared.contraction.pulled_reference.copy()
        else:
            self.resource = prepared.certificate.reference.copy()
            from .mgalgebra import Quadratic

            self.quadratic = Quadratic(0, list(self.resource.quotient.linear), [Bits(u) for u in self.resource.quotient.upper])
            self.tensor = n.restricted.clifford.copy()
            self.tensor.boundary = self.tensor.boundary[: len(n.boundary.keep)]
        for j in range(len(self.quadratic.linear)):
            self.quadratic.linear[j] = mod4(self.quadratic.linear[j] + 2 * prepared.sector_signs[j].parity_and(shift))
        self.constant = mod8(
            n.restricted.clifford.constant + n.phase_constant + 2 * qvalue(shift, n.traced.clifford.linear, n.traced.clifford.upper)
        )
        for j in range(len(n.boundary.keep)):
            if n.restricted.clifford.boundary[j][1] ^ n.traced.clifford.boundary[j][0].parity_and(shift):
                self.base.set(j)
        for j in range(len(n.magic)):
            bra = n.bra_offsets[j] ^ n.maps.bra_magic[j].parity_and(shift)
            ket = n.ket_offsets[j] ^ n.maps.ket_magic[j].parity_and(shift)
            if bra:
                self.bra_after.set(j)
            if ket:
                self.ket_after.set(j)
            self.phase_update(
                j,
                -n.reference_exponents[j] * ((-1 if bra else 1) - (-1 if n.bra_offsets[j] else 1)),
                n.reference_exponents[j] * ((-1 if ket else 1) - (-1 if n.ket_offsets[j] else 1)),
            )
            self.constant = mod8(
                self.constant + n.reference_exponents[j] * (ket - n.ket_offsets[j] - bra + n.bra_offsets[j])
            )
        if prepared.contraction is not None:
            self.elimination = prepared.contraction.clifford

    def phase_update(self, j: int, bra: int, ket: int) -> None:
        prepared = self.prepared

        def add(row: Bits, coefficient: int) -> None:
            if mod8(coefficient):
                phase_add_even(self.quadratic.linear, self.quadratic.upper, [(row, mod8(coefficient))])

        if prepared.bra_phase[j] == prepared.ket_phase[j]:
            add(prepared.bra_phase[j], bra + ket)
        else:
            add(prepared.bra_phase[j], bra)
            add(prepared.ket_phase[j], ket)

    def update_common(self, frame: Frame, physical: int) -> None:
        if self.zero:
            return
        changed = (frame.x ^ self.common_previous.x) | (frame.z ^ self.common_previous.z)
        for bit in changed.indices():
            if physical <= bit < physical + len(self.common.exponents):
                j = bit - physical
                self.common.exponents[j] = mod8(
                    (-self.plan_magic[j] if frame.x.bit(bit) else self.plan_magic[j]) + 4 * frame.z.bit(bit)
                )
        self.common_previous = frame.copy()

    def update(self, frame: Frame, physical: int) -> None:
        """One incremental update from ``self.previous`` to ``frame`` (telescoping;
        the engine calls this once with the final frame)."""
        self.update_common(frame, physical)
        if self.prepared.certificate is None or self.zero:
            return
        n = self.prepared.parent.reference
        changed = (frame.x ^ self.previous.x) | (frame.z ^ self.previous.z)
        for bit in changed.indices():
            if n.physical <= bit < n.physical + len(n.magic):
                j = bit - n.physical

                def exponent(f: Frame, j: int = j, bit: int = bit) -> int:
                    return mod8((-self.plan_magic[j] if f.x.bit(bit) else self.plan_magic[j]) + 4 * f.z.bit(bit))

                delta = self.common.exponents[j] - exponent(self.previous)
                self.phase_update(
                    j,
                    -delta * (-1 if self.bra_after.bit(j) else 1),
                    delta * (-1 if self.ket_after.bit(j) else 1),
                )
                self.constant = mod8(
                    self.constant + delta * (self.ket_after.bit(j) - self.bra_after.bit(j))
                )
        flip = frame.x ^ self.previous.x
        for j in range(len(n.boundary.keep)):
            if n.boundary.keep[j].parity_and(flip):
                self.base.flip(j)
        self.previous = frame.copy()
        if self.elimination is None:
            return
        if not self.elimination.matches(self.quadratic):
            self.changed_elimination = CliffordContraction(self.prepared.contraction.columns, self.quadratic)
            self.elimination = self.changed_elimination
            self.geometry_updates += 1
        else:
            self.geometry_reuses += 1

    def weighted(self, frame: Frame) -> list[tuple[object, Ket]]:
        """magna ``SamplingNetworkSession::weighted`` (affine_proposal.hpp:300-308)."""
        from .mgscalar import Scalar

        self.update(frame, self.prepared.parent.reference.physical)
        if self.zero:
            return []
        n = self.prepared.parent.reference
        k = self.elimination.evaluate(
            len(n.boundary.keep),
            self.base,
            self.quadratic.linear,
            n.restricted.clifford.power,
            self.constant,
        )
        terms: list[tuple[object, Ket]] = []
        if not k.zero:
            coefficient = self.prepared.certificate.reference.entries[0].coefficient
            terms.append((coefficient, k))
        return terms

    def mass_committed(self, frame: Frame) -> "object":
        """magna ``mass_committed`` (affine_proposal.hpp:325-335)."""
        self.committed.synchronize(frame)
        b = self.committed.boundary
        if b.zero:
            from .mgscalar import Scalar

            return Scalar((0, 0, 0, 0), 0)
        if self.prepared.contraction is not None:
            terms = self.weighted(frame)
            return boundary_sum(terms, b.events, b.outcomes)
        # unprepared certificate: full expansion path (host fallback)
        return boundary_sum(self._expanded(frame), b.events, b.outcomes)

    def _expanded(self, frame: Frame) -> list[tuple[object, Ket]]:
        self.update_common(frame, self.prepared.parent.reference.physical)
        n = self.prepared.parent.reference
        if self.resource is not None:
            self.update(frame, n.physical)
            if self.zero:
                return []
            self.resource.quotient.linear = list(self.quadratic.linear)
            self.resource.quotient.upper = [Bits(u) for u in self.quadratic.upper]
            self.tensor.constant = self.constant
            for j in range(len(self.tensor.boundary)):
                self.tensor.boundary[j] = (self.tensor.boundary[j][0], self.base.bit(j))
            return phase_states(self.tensor, self.resource)
        caps: list[int] = []
        actual = self.committed.actual_closed
        for j in range(len(self.prepared.parent.closed)):
            caps.append(actual.bit(j))
        result = n.evaluate(frame, self.plan_magic, caps, False, reference_only=True, common=self.common)
        return result.terms


# --------------------------------------------------------------------------------------
# completed totals / contract probability terms
# --------------------------------------------------------------------------------------
def contract_probability_terms(
    source: list[tuple[object, Ket]], keep: list[Bits], events: list[Bits], values: list[int]
) -> list[tuple[object, Ket]]:
    """magna ``contract_probability_terms`` (reference_network.hpp:6-40)."""
    terms: list[tuple[object, Ket]] = []
    for coefficient, k in source:
        forms = transpose(k.columns, k.width)
        equations: list[Bits] = []
        rhs = Bits(0)
        for j in range(len(events)):
            equations.append(xors(forms, events[j]))
            if values[j] ^ events[j].parity_and(k.base):
                rhs.set(j)
        support = Factor(equations, len(k.columns))
        if not support.consistent(rhs):
            continue
        shift = support.solve(rhs)
        q = restrict_q(k.linear, k.upper, shift, support.kernel)
        base = k.base ^ xors(k.columns, shift)
        out = Ket()
        out.width = len(keep)
        out.base = parities(keep, base)
        for axis in support.kernel:
            image = xors(k.columns, axis)
            out.columns.append(parities(keep, image))
        out.linear = q.linear
        out.upper = q.upper
        out.phase = mod8(k.phase + 2 * q.constant)
        out.power = k.power
        out = contract(out)
        if not out.zero:
            terms.append((coefficient, out))
    return terms


def completed_total(
    network: CompiledNetwork,
    reference: ReferenceNetworkTable,
    frame: Frame,
    plan_magic: list[int],
    caps_rows: list[Bits],
    committed: ReferenceHistoryBoundary | None,
    common: ReferenceTransform | None,
    fidelity_common: bool,
) -> "object":
    """magna ``completed_total`` (file_execution.hpp:403-425)."""
    from .mgscalar import Scalar

    total = Scalar((0, 0, 0, 0), 0)
    if committed is None or not committed.boundary.zero:
        caps = list(reference.selection)
        if committed is not None:
            for row in caps_rows:
                caps.append(committed.value(row))
        use_common = common if fidelity_common else None
        result = reference.reference.evaluate(
            frame, plan_magic, caps, False, reference_only=True, common=use_common
        )
        total = boundary_sum(result.terms, [], [])
    return total
