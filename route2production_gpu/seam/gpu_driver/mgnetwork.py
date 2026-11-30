# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the files under core/magna/native/:
#   evaluate/query_compiler.hpp
#   evaluate/trace_query.hpp
#   evaluate/single_trace.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Prepared boundary query networks — CPU reference semantics.

Faithful transcription of magna upstream ``evaluate/query_compiler.hpp`` and
``evaluate/trace_query.hpp`` (5684747):

* ``TraceFactor`` (single_trace.hpp:25-43 — rows/dual/factor)
* ``NetworkMaps`` constructor (query_compiler.hpp:48-75)
* ``CompiledNetwork.reduce`` (query_compiler.hpp:153-280; both the production
  runtime algebra and the compile-time prepare_algebra branch)
* ``CompiledNetwork.evaluate_fixed`` (query_compiler.hpp:285-343)
* ``CompiledNetwork.evaluate`` (query_compiler.hpp:344-354)
* ``expand_trace_query`` (trace_query.hpp:138-254)
* ``inherited_trace_states`` (single_trace.hpp:295-378)
* ``boundary_sum`` (trace_query.hpp:16-47)
* ``build_network`` — the compile_network pipeline (query_compiler.hpp:460-602)
  with the traced kernel as input (used by the synthetic schedule generator).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .mgbits import Bits, Factor, unit, xors, transpose
from .mgalgebra import (
    PhaseTerms,
    mod4,
    mod8,
    phase_add_even,
    phase_terms,
    phase_image_basis,
    PolynomialQuotient,
    Quadratic,
    qvalue,
    restrict_q,
)
from .mgcontraction import Ket, contract
from .mgphase import (
    PhaseTensor,
    PhaseResource,
    phase_resource,
    phase_states,
    absorb_phase,
    phase_quotient,
    resource_entries,
)
from .mgcertificate import ResourceCertificate
from .mgscalar import Scalar, omega


class LogicError(RuntimeError):
    pass


class TraceFactor:
    """magna ``TraceFactor`` (single_trace.hpp:25-43)."""

    def __init__(self, rows: list[Bits], n: int):
        self.n = n
        self.rows = [Bits(r) for r in rows]
        self.factor = Factor(self.rows, n)
        self.dual = transpose(self.factor.kernel, n)


class NetworkMaps:
    """magna ``NetworkMaps`` (query_compiler.hpp:21-76)."""

    def __init__(self, traced_clifford: PhaseTensor, traced_bra: PhaseTerms, traced_ket: PhaseTerms,
                 magic: PhaseTerms, keep: int):
        forms = [Bits(a) for a, _ in traced_clifford.boundary]
        self.dimension = traced_clifford.n
        self.kept = keep
        self.forms = forms
        self.bra = [Bits(a) for a, _ in traced_bra]
        self.ket = [Bits(a) for a, _ in traced_ket]
        self.upper = [Bits(u) for u in traced_clifford.upper]
        self.linear = list(traced_clifford.linear)
        self.algebra: list[ResourceCertificate] = []
        equations = forms[keep:]
        self.events = TraceFactor(equations, self.dimension)
        ev = self.events

        def restrict(rows: list[Bits]) -> list[Bits]:
            return [xors(ev.dual, row) for row in rows]

        self.restricted_forms = restrict(forms[:keep])
        self.restricted_bra = restrict(self.bra)
        self.restricted_ket = restrict(self.ket)
        self.restricted = restrict_q(self.linear, self.upper, Bits(0), ev.factor.kernel)
        polar = [Bits(u) for u in self.upper]
        for j in range(self.dimension):
            if self.linear[j] & 1:
                polar[j].set(j)
            for k in self.upper[j].indices():
                polar[k].set(j)
        self.event_polar = [xors(polar, axis) for axis in ev.factor.kernel]

        def mmap(coords: list[Bits], magic_terms: PhaseTerms) -> tuple[list[Bits], list[Bits]]:
            original: list[Bits] = []
            reduced: list[Bits] = []
            for mask, _ in magic_terms:
                row = xors(coords, mask)
                original.append(row)
                reduced.append(xors(ev.dual, row))
            return original, reduced

        self.bra_magic, self.bra_reduced = mmap(self.bra, magic)
        self.ket_magic, self.ket_reduced = mmap(self.ket, magic)

    def matches(self, traced_clifford: PhaseTensor, traced_bra: PhaseTerms, traced_ket: PhaseTerms, keep: int) -> bool:
        t = traced_clifford
        if self.dimension != t.n or self.kept != keep or self.upper != t.upper:
            return False
        for j in range(t.n):
            if (self.linear[j] ^ t.linear[j]) & 1:
                return False

        def same(rows: list[Bits], terms: PhaseTerms) -> bool:
            return len(rows) == len(terms) and all(rows[j] == terms[j][0] for j in range(len(rows)))

        return same(self.forms, t.boundary) and same(self.bra, traced_bra) and same(self.ket, traced_ket)


@dataclass
class BoundarySpec:
    keep: list[Bits]
    events: list[Bits]
    x: Bits
    z: Bits


@dataclass
class TracePairingKernel:
    clifford: PhaseTensor = field(default_factory=PhaseTensor)
    bra: PhaseTerms = field(default_factory=list)
    ket: PhaseTerms = field(default_factory=list)

    def copy(self) -> "TracePairingKernel":
        p = TracePairingKernel()
        p.clifford = self.clifford.copy()
        p.bra = [(Bits(a), c) for a, c in self.bra]
        p.ket = [(Bits(a), c) for a, c in self.ket]
        return p


@dataclass
class Frame:
    x: Bits = field(default_factory=Bits)
    z: Bits = field(default_factory=Bits)
    p: int = 0

    def copy(self) -> "Frame":
        return Frame(Bits(self.x), Bits(self.z), self.p)


@dataclass
class ReferenceTransform:
    exponents: list[int] = field(default_factory=list)


@dataclass
class BoundaryResult:
    tensor: PhaseTensor = field(default_factory=PhaseTensor)
    resource: PhaseResource | None = None
    terms: list[tuple[Scalar, Ket]] = field(default_factory=list)
    affine: bool = False
    resource_constructions: int = 0
    phase_coordinate_constructions: int = 0


@dataclass
class TraceReduction:
    result: BoundaryResult = field(default_factory=BoundaryResult)
    pairing: TracePairingKernel = field(default_factory=TracePairingKernel)
    source: PhaseTensor = field(default_factory=PhaseTensor)
    has_source: bool = False


class CompiledNetwork:
    """magna ``CompiledNetwork`` (query_compiler.hpp:123-354)."""

    def __init__(self):
        self.boundary = BoundarySpec([], [], Bits(0), Bits(0))
        self.input_dimension = 0
        self.physical = 0
        self.phase_dimension = 0
        self.maps: NetworkMaps | None = None
        self.event_support: TraceFactor | None = None
        self.reference_outcomes: list[int] = []
        self.magic: PhaseTerms = []
        self.fixed_phase: PhaseTerms = []
        self.bra_offsets: list[int] = []
        self.ket_offsets: list[int] = []
        self.fixed_source = PhaseTensor()
        self.reference_exponents: list[int] = []
        self.phase_constant = 0
        self.traced = TracePairingKernel()
        self.restricted = TracePairingKernel()
        self.joint: ResourceCertificate | None = None
        self.stable_pairing: ResourceCertificate | None = None
        self.inherited: ResourceCertificate | None = None
        self.reduction_algebra: list[ResourceCertificate] = []
        self.reference_zero = False
        self.joint_fixed_domain = False
        self.diagnostics = {"resource_constructions": 0, "phase_coordinate_constructions": 0}

    # -- reduce ----------------------------------------------------------------
    def reduce(
        self,
        frame: Frame,
        exponents: list[int],
        outcomes: list[int],
        reference_only: bool = False,
        absorb: bool = True,
        common: ReferenceTransform | None = None,
        prepare_algebra: list[ResourceCertificate] | None = None,
    ) -> TraceReduction:
        """magna ``CompiledNetwork::reduce`` (query_compiler.hpp:153-280)."""
        reduced = TraceReduction()
        b = reduced.result.tensor
        b.output_count = len(self.boundary.keep)
        b.boundary = [(Bits(0), 0) for _ in self.boundary.keep]
        if self.traced.clifford.zero:
            b.zero = True
            return reduced
        gamma = self.restricted.copy()
        reduced.pairing = gamma
        t = gamma.clifford
        rhs = Bits(0)
        for j in range(len(outcomes)):
            if (
                outcomes[j]
                ^ self.traced.clifford.boundary[len(self.boundary.keep) + j][1]
                ^ self.boundary.events[j].parity_and(frame.x)
            ):
                rhs.set(j)
        if not self.event_support.factor.consistent(rhs):
            b.zero = True
            return reduced
        shift = self.event_support.factor.solve(rhs)
        for j in range(t.n):
            t.linear[j] = mod4(t.linear[j] + 2 * self.maps.event_polar[j].parity_and(shift))
        t.constant = mod8(
            t.constant
            + 2 * qvalue(shift, self.traced.clifford.linear, self.traced.clifford.upper)
            + 4 * (self.boundary.x.parity_and(frame.z) ^ self.boundary.z.parity_and(frame.x))
        )

        def offset(rows: PhaseTerms, original: PhaseTerms) -> None:
            for j in range(len(rows)):
                rows[j] = (rows[j][0], rows[j][1] ^ original[j][0].parity_and(shift))

        offset(t.boundary, self.traced.clifford.boundary)
        offset(gamma.bra, self.traced.bra)
        offset(gamma.ket, self.traced.ket)
        for j in range(len(t.boundary)):
            t.boundary[j] = (
                t.boundary[j][0],
                t.boundary[j][1] ^ self.boundary.keep[j].parity_and(frame.x),
            )
        source = self.fixed_source.copy()
        reduced.source = source
        reduced.has_source = True
        b = t.copy()  # C++ `b = t` is a copy: the pairing kernel keeps the pre-absorb state
        b.terms = [(Bits(a), c) for a, c in self.fixed_phase]
        b.constant = mod8(b.constant + self.phase_constant)
        increments: PhaseTerms = []
        source_increments: PhaseTerms = []
        for j in range(len(self.magic)):
            reference = self.reference_exponents[j]
            if common is not None and j < len(common.exponents):
                actual = common.exponents[j]
            else:
                actual = mod8(
                    (-exponents[j] if frame.x.bit(self.physical + j) else exponents[j])
                    + 4 * frame.z.bit(self.physical + j)
                )
            delta = mod8((actual - reference) * (-1 if self.magic[j][1] else 1))
            if delta:
                source_increments.append((self.magic[j][0], delta))

            def update(original: list[Bits], offsets: list[int], sign: int, _j=j, _actual=actual, _reference=reference) -> int:
                before = offsets[_j]
                after = before ^ original[_j].parity_and(shift)
                signed_actual = _actual * (-1 if after else 1)
                difference = mod8(sign * (signed_actual - _reference * (-1 if before else 1)))
                b.constant = mod8(b.constant + sign * (_actual * after - _reference * before))
                return difference

            bra = update(self.maps.bra_magic, self.bra_offsets, -1)
            ket = update(self.maps.ket_magic, self.ket_offsets, 1)
            if self.maps.bra_reduced[j] == self.maps.ket_reduced[j]:
                bra = mod8(bra + ket)
                ket = 0
            if bra:
                increments.append((self.maps.bra_reduced[j], bra))
            if ket:
                increments.append((self.maps.ket_reduced[j], ket))
        phase_add_even(b.linear, b.upper, increments)
        phase_add_even(source.linear, source.upper, source_increments)
        if not absorb:
            reduced.result.tensor = b
            return reduced
        if prepare_algebra is not None:
            network = self

            def algebra(actual: PhaseTensor, stage: int) -> PolynomialQuotient:
                if stage < len(network.maps.algebra):
                    transported = network.maps.algebra[stage].transport(actual)
                    if transported is not None:
                        prepare_algebra.append(
                            ResourceCertificate(actual, _resource_with_quotient(transported.quotient))
                        )
                        return prepare_algebra[-1].reference.quotient
                resource = PhaseResource()
                resource.quotient = phase_quotient(actual)
                prepare_algebra.append(ResourceCertificate(actual, resource))
                if stage == len(network.maps.algebra):
                    network.maps.algebra.append(prepare_algebra[-1])
                return prepare_algebra[-1].reference.quotient

            b = absorb_phase(b, algebra)
        else:
            b = self.runtime_absorb(b, reference_only)
        reduced.result.tensor = b
        return reduced

    # -- runtime absorb (shared by the torch engine's per-lane fallback) --------
    def runtime_absorb(self, tensor: PhaseTensor, reference_only: bool = False) -> PhaseTensor:
        """The production runtime algebra of ``reduce`` (query_compiler.hpp:244-277):
        reduction_algebra transport, the all-even fast path, else a fresh
        quotient (counted as a phase_coordinate_construction)."""
        network = self

        def algebra(actual: PhaseTensor, stage: int) -> PolynomialQuotient:
            if stage < len(network.reduction_algebra):
                transported = network.reduction_algebra[stage].transport(actual, prepared_only=reference_only)
                if transported is not None:
                    return transported.quotient
            if all(not (c & 1) for _, c in actual.terms):
                q = PolynomialQuotient()
                q.linear = list(actual.linear)
                q.upper = [Bits(u) for u in actual.upper]
                phase_add_even(q.linear, q.upper, actual.terms)
                return q
            if reference_only:
                raise LogicError("reference network does not cover this reduced phase coordinate domain")
            network.diagnostics["phase_coordinate_constructions"] += 1
            return phase_quotient(actual)

        return absorb_phase(tensor, algebra)

    # -- fixed certificate fast path ------------------------------------------
    def fixed_certificate(self) -> ResourceCertificate | None:
        if self.stable_pairing is not None:
            return self.stable_pairing
        return self.joint if (self.joint_fixed_domain and self.joint is not None) else None

    def evaluate_fixed(
        self,
        certificate: ResourceCertificate,
        frame: Frame,
        exponents: list[int],
        outcomes: list[int],
        common: ReferenceTransform | None = None,
    ) -> BoundaryResult:
        """magna ``CompiledNetwork::evaluate_fixed`` (query_compiler.hpp:285-343)."""
        result = BoundaryResult()
        tensor = self.restricted.clifford.copy()
        rhs = Bits(0)
        for j in range(len(outcomes)):
            if outcomes[j] ^ self.reference_outcomes[j] ^ self.boundary.events[j].parity_and(frame.x):
                rhs.set(j)
        if not self.event_support.factor.consistent(rhs):
            tensor.zero = True
            result.tensor = tensor
            return result
        shift = self.event_support.factor.solve(rhs)
        result.resource = certificate.reference.copy()
        q = result.resource.quotient
        for j in range(tensor.n):
            q.linear[j] = mod4(q.linear[j] + 2 * self.maps.event_polar[j].parity_and(shift))
        tensor.constant = mod8(
            tensor.constant
            + self.phase_constant
            + 2 * qvalue(shift, self.traced.clifford.linear, self.traced.clifford.upper)
            + 4 * (self.boundary.x.parity_and(frame.z) ^ self.boundary.z.parity_and(frame.x))
        )
        for j in range(len(tensor.boundary)):
            tensor.boundary[j] = (
                tensor.boundary[j][0],
                tensor.boundary[j][1]
                ^ self.traced.clifford.boundary[j][0].parity_and(shift)
                ^ self.boundary.keep[j].parity_and(frame.x),
            )
        increments: PhaseTerms = []
        for j in range(len(self.magic)):
            if common is not None and j < len(common.exponents):
                actual = common.exponents[j]
            else:
                actual = mod8(
                    (-exponents[j] if frame.x.bit(self.physical + j) else exponents[j])
                    + 4 * frame.z.bit(self.physical + j)
                )

            def coefficient(before: int, row: Bits, sign: int, _j=j, _actual=actual) -> int:
                after = before ^ row.parity_and(shift)
                tensor.constant = mod8(
                    tensor.constant + sign * (_actual * after - self.reference_exponents[_j] * before)
                )
                return mod8(
                    sign
                    * (_actual * (-1 if after else 1) - self.reference_exponents[_j] * (-1 if before else 1))
                )

            bra = coefficient(self.bra_offsets[j], self.maps.bra_magic[j], -1)
            ket = coefficient(self.ket_offsets[j], self.maps.ket_magic[j], 1)
            if self.maps.bra_reduced[j] == self.maps.ket_reduced[j]:
                bra = mod8(bra + ket)
                ket = 0
            if bra:
                increments.append((self.maps.bra_reduced[j], bra))
            if ket:
                increments.append((self.maps.ket_reduced[j], ket))
        phase_add_even(q.linear, q.upper, increments)
        result.terms = phase_states(tensor, result.resource)
        result.resource.constructive_terms = len(result.terms)
        result.tensor = tensor
        return result

    # -- main entry -------------------------------------------------------------
    def evaluate(
        self,
        frame: Frame,
        exponents: list[int],
        outcomes: list[int],
        affine_only: bool = False,
        reference_only: bool = False,
        common: ReferenceTransform | None = None,
    ) -> BoundaryResult:
        """magna ``CompiledNetwork::evaluate`` (query_compiler.hpp:344-354)."""
        if reference_only and not affine_only:
            certificate = self.fixed_certificate()
            if certificate is not None:
                return self.evaluate_fixed(certificate, frame, exponents, outcomes, common)
        return expand_trace_query(
            self.reduce(frame, exponents, outcomes, reference_only=reference_only, absorb=True, common=common),
            affine_only,
            reference_only=reference_only,
            joint_reference=self.joint,
            inherited_reference=self.inherited,
            diagnostics=self.diagnostics,
        )


def _resource_with_quotient(quotient: PolynomialQuotient) -> PhaseResource:
    r = PhaseResource()
    r.quotient = quotient
    return r


def expand_trace_query(
    reduction: TraceReduction,
    affine_only: bool,
    reference_only: bool = False,
    joint_reference: ResourceCertificate | None = None,
    inherited_reference: ResourceCertificate | None = None,
    diagnostics: dict | None = None,
) -> BoundaryResult:
    """magna ``expand_trace_query`` (trace_query.hpp:138-254)."""
    result = reduction.result
    b = result.tensor
    if diagnostics is None:
        diagnostics = {"resource_constructions": 0, "phase_coordinate_constructions": 0}
    if b.zero:
        return result
    transported = joint_reference.transport(b, prepared_only=reference_only) if joint_reference else None
    if reference_only and transported is None and inherited_reference is None:
        raise LogicError("reference network does not cover this phase representation")
    if transported is not None:
        non_clifford = len(transported.quotient.axes) > 0
    elif inherited_reference is not None and not affine_only:
        non_clifford = True
    else:
        non_clifford = len(phase_quotient(b).axes) > 0
    if affine_only and non_clifford:
        return result
    inherited: PhaseResource | None = None
    joint_ready = False
    inherited_ready = False
    prepared_mode = joint_reference is not None or inherited_reference is not None
    if transported is not None:
        result.resource = transported
        joint_ready = True
    elif not prepared_mode and not reference_only:
        diagnostics["resource_constructions"] += 1
        result.resource = phase_resource(b)
        joint_ready = True
    if non_clifford or inherited_reference is not None:
        reused = (
            inherited_reference.transport(reduction.source, prepared_only=reference_only)
            if inherited_reference
            else None
        )
        if reused is not None:
            inherited = reused
            inherited_ready = True
        elif not prepared_mode and not reference_only:
            diagnostics["resource_constructions"] += 1
            inherited = phase_resource(reduction.source)
            inherited_ready = True
    evaluated = False

    def joint() -> None:
        result.terms = phase_states(b, result.resource)

    def product() -> None:
        result.terms = inherited_trace_states(reduction.pairing, inherited)

    def evaluate_candidates(try_joint: bool, try_inherited: bool) -> None:
        nonlocal evaluated
        prefer_product = try_inherited and (
            not try_joint
            or (
                len(resource_entries(inherited)) > 0
                and len(resource_entries(inherited))
                <= len(resource_entries(result.resource)) // len(resource_entries(inherited))
            )
        )
        for candidate in range(2):
            use_product = prefer_product != (candidate == 0)
            if (use_product and not try_inherited) or (not use_product and not try_joint):
                continue
            if use_product:
                product()
            else:
                joint()
            evaluated = True
            break

    evaluate_candidates(joint_ready, inherited_ready)
    if not evaluated and prepared_mode and not reference_only:
        new_joint = False
        new_inherited = False
        if not joint_ready:
            diagnostics["resource_constructions"] += 1
            result.resource = phase_resource(b)
            new_joint = True
        if non_clifford and not inherited_ready:
            diagnostics["resource_constructions"] += 1
            inherited = phase_resource(reduction.source)
            new_inherited = True
        evaluate_candidates(new_joint, new_inherited)
    if not evaluated:
        raise LogicError("reference network does not cover this phase representation")
    if result.resource is not None:
        result.resource.constructive_terms = len(result.terms)
    if len(result.terms) == 1:
        c, k = result.terms[0]
        try:
            result.affine = (
                all(v == 0 for v in k.linear)
                and all(v.empty() for v in k.upper)
                and (c * omega(k.phase, k.power)).real_sign() > 0
            )
        except ValueError:
            # magna's real_sign throws for a non-real single term; the affine
            # flag is not part of the replay outputs, so the reference records
            # affine=False instead of crashing on synthetic fixtures.
            result.affine = False
    result.resource_constructions = diagnostics["resource_constructions"]
    result.phase_coordinate_constructions = diagnostics["phase_coordinate_constructions"]
    return result


def inherited_trace_states(gamma: TracePairingKernel, source: PhaseResource | None) -> list[tuple[Scalar, Ket]]:
    """magna ``inherited_trace_states`` (single_trace.hpp:295-378)."""
    if source is None:
        return []
    t = gamma.clifford.copy()

    def transport(coords: PhaseTerms, sign: int) -> PhaseTerms:
        rows: list[Bits] = []
        base = Bits(0)
        for j in range(len(coords)):
            rows.append(coords[j][0])
            if coords[j][1]:
                base.set(j)
        q = restrict_q(source.quotient.linear, source.quotient.upper, base, transpose(rows, t.n))
        t.constant = mod8(t.constant + sign * 2 * q.constant)
        for j in range(t.n):
            t.linear[j] = mod4(t.linear[j] + sign * q.linear[j])
            t.upper[j] ^= q.upper[j]
        axes: PhaseTerms = []
        for a in source.quotient.axes:
            axes.append((xors(rows, a), (base & a).parity()))
        return axes

    bra = transport(gamma.bra, -1)
    ket = transport(gamma.ket, 1)
    rows: list[Bits] = []
    base = Bits(0)
    for j in range(len(t.boundary)):
        rows.append(t.boundary[j][0])
        if t.boundary[j][1]:
            base.set(j)
    columns = transpose(rows, t.n)
    out: list[tuple[Scalar, Ket]] = []
    entries = resource_entries(source)
    for left in entries:
        for right in entries:
            equations: list[Bits] = []
            rhs = Bits(0)
            updates: PhaseTerms = []
            constant = t.constant

            def add(entry, axes: PhaseTerms, sign: int):
                nonlocal constant

                def form(a: Bits) -> tuple[Bits, int]:
                    row = Bits(0)
                    bit = 0
                    for j in a.indices():
                        row ^= axes[j][0]
                        bit ^= axes[j][1]
                    return row, bit

                for a, v in entry.constraints:
                    row, bit = form(a)
                    if v ^ bit:
                        rhs.set(len(equations))
                    equations.append(row)
                for a, c in entry.parities:
                    row, bit = form(a)
                    constant = mod8(constant + sign * 2 * c * bit)
                    updates.append((row, sign * 2 * c * (-1 if bit else 1)))

            add(left, bra, -1)
            add(right, ket, 1)
            linear = list(t.linear)
            upper = [Bits(u) for u in t.upper]
            phase_add_even(linear, upper, updates)
            factor = Factor(equations, t.n)
            if not factor.consistent(rhs):
                continue
            shift = factor.solve(rhs)
            q = restrict_q(linear, upper, shift, factor.kernel)
            k = Ket()
            k.width = len(rows)
            k.base = base ^ xors(columns, shift)
            k.power = t.power
            k.phase = mod8(constant + 2 * q.constant)
            k.linear = q.linear
            k.upper = q.upper
            for a in factor.kernel:
                k.columns.append(xors(columns, a))
            k = contract(k)
            if not k.zero:
                out.append((left.coefficient.conjugate() * right.coefficient, k))
    return out


def boundary_sum(terms: list[tuple[Scalar, Ket]], rows: list[Bits], values: list[int]) -> Scalar:
    """magna ``boundary_sum`` (trace_query.hpp:16-47)."""
    if len(rows) != len(values):
        raise ValueError("boundary event shape")
    for v in values:
        if v not in (0, 1):
            raise ValueError("binary boundary outcome required")
    total = Scalar((0, 0, 0, 0), 0)
    for coefficient, k in terms:
        forms = transpose(k.columns, k.width)
        equations: list[Bits] = []
        rhs = Bits(0)
        for j in range(len(rows)):
            equations.append(xors(forms, rows[j]))
            if values[j] ^ rows[j].parity_and(k.base):
                rhs.set(j)
        f = Factor(equations, len(k.columns))
        if not f.consistent(rhs):
            continue
        shift = f.solve(rhs)
        q = restrict_q(k.linear, k.upper, shift, f.kernel)
        scalar = Ket()
        scalar.width = k.width
        scalar.base = Bits(k.base)
        scalar.columns = [Bits(0) for _ in f.kernel]  # magna: resize() — empty columns
        scalar.linear = q.linear
        scalar.upper = q.upper
        scalar.phase = mod8(k.phase + 2 * q.constant)
        scalar.power = k.power
        scalar = contract(scalar)
        if not scalar.zero:
            total = total + coefficient * omega(scalar.phase, scalar.power)
    return total


# --------------------------------------------------------------------------------------
# compile-side pipeline (synthetic schedule generator / schedule rebuild)
# --------------------------------------------------------------------------------------
@dataclass
class DeferredTraceSide:
    """magna ``DeferredTraceSide`` (single_trace.hpp:63-67) — the deep-table
    reconstruction input exported by bc.selmany2 ``trace_side``."""

    clifford: Ket = field(default_factory=Ket)
    phase: PhaseTerms = field(default_factory=list)
    trace_width: int = 0
    phase_axes: int = 0


class TracePairingGeometry:
    """magna ``TracePairingGeometry`` (single_trace.hpp:74-87)."""

    def __init__(self, side: DeferredTraceSide):
        k = side.clifford
        m = len(k.columns)
        self.forms = transpose(k.columns, k.width)
        self.trace = [Bits(f) for f in self.forms[: side.trace_width]]
        self.pairing = TraceFactor(self.trace, m)
        self.ket_basis = [unit(j) for j in range(m)] + [Bits(r) for r in self.pairing.factor.kernel]
        self.ket_dual = transpose(self.ket_basis, m)


def pair_trace_kernel(
    side: DeferredTraceSide, keep: list[Bits], x: Bits, z: Bits, max_doubled: int
) -> tuple[PhaseTensor, TracePairingKernel]:
    """magna ``pair_trace_kernel`` (single_trace.hpp:173-261) — implicit Gamma_E
    from one C and its conjugate.  Returns ``(joined, saved)``; the caller moves
    ``joined`` into ``saved.clifford`` when it is zero (compile_network)."""
    k = side.clifford
    m = len(k.columns)
    width = side.trace_width
    b = PhaseTensor()
    saved = TracePairingKernel()
    b.output_count = len(keep)
    b.boundary = [(Bits(0), 0) for _ in keep]
    if k.zero:
        b.zero = True
        return b, saved
    geometry = TracePairingGeometry(side)
    forms = geometry.forms
    trace = geometry.trace
    pairing = geometry.pairing
    b.n = m + len(pairing.factor.kernel)
    if b.n > max_doubled:
        raise LogicError(f"doubled network exceeds the path-variable budget: {b.n} > {max_doubled}")
    if not pairing.factor.consistent(x):
        b.zero = True
        b.n = 0
        return b, saved
    delta = pairing.factor.solve(x)
    q = restrict_q(k.linear, k.upper, delta, geometry.ket_basis)
    b.linear = list(q.linear)
    b.upper = [Bits(u) for u in q.upper]
    for j in range(m):
        b.linear[j] = mod4(b.linear[j] - k.linear[j])
        b.upper[j] ^= k.upper[j]
    b.power = 2 * k.power
    b.constant = mod8(2 * (x & z).count() + 2 * q.constant)
    ket_dual = geometry.ket_dual
    zr = xors(trace, z)
    zb = z.parity_and(k.base) ^ zr.parity_and(delta)
    b.constant = mod8(b.constant + 4 * zb)
    phase_add_even(b.linear, b.upper, [(xors(ket_dual, zr), 4)])
    gram_rows: list[Bits] = []
    gram_base = Bits(0)

    def append(row: Bits, bit: int) -> None:
        if bit:
            gram_base.set(len(gram_rows))
        gram_rows.append(row)

    for row in keep:
        append(xors(trace, row), row.parity_and(k.base))
    for j in range(side.phase_axes):
        append(forms[width + j], k.base.bit(width + j))
    for j in range(side.phase_axes):
        append(
            xors(ket_dual, forms[width + j]),
            k.base.bit(width + j) ^ forms[width + j].parity_and(delta),
        )
    gram = Ket()
    gram.width = len(gram_rows)
    gram.base = gram_base
    gram.columns = transpose(gram_rows, b.n)
    gram.linear = list(b.linear)
    gram.upper = [Bits(u) for u in b.upper]
    gram.power = b.power
    gram.phase = b.constant
    gram = contract(gram)
    if gram.zero:
        b.zero = True
        b.n = 0
        return b, saved
    mapped = transpose(gram.columns, gram.width)
    b.n = len(gram.columns)
    b.linear = list(gram.linear)
    b.upper = [Bits(u) for u in gram.upper]
    b.power = gram.power
    b.constant = gram.phase
    for j in range(len(keep)):
        b.boundary[j] = (mapped[j], int(gram.base.bit(j)))
    saved.clifford = b.copy()
    for j in range(side.phase_axes):
        saved.bra.append((mapped[len(keep) + j], int(gram.base.bit(len(keep) + j))))
        saved.ket.append(
            (mapped[len(keep) + side.phase_axes + j], int(gram.base.bit(len(keep) + side.phase_axes + j)))
        )
    return b, saved


def compile_network_from_side(
    side: DeferredTraceSide,
    magic: PhaseTerms,
    exponents: list[int],
    boundary: BoundarySpec,
    physical: int,
    max_doubled: int = 131072,
    stable_reference: bool = False,
) -> CompiledNetwork:
    """``compile_network`` (query_compiler.hpp:460-602) entry half on an exported
    trace side: pair_trace_kernel on the joined keep++events rows, then the
    already-transcribed build_network pipeline (shared with the synthetic
    fixture).  Reference networks pass ``stable_reference=True``."""
    rows = [Bits(r) for r in boundary.keep] + [Bits(e) for e in boundary.events]
    joined, traced = pair_trace_kernel(side, rows, boundary.x, boundary.z, max_doubled)
    if joined.zero:
        traced.clifford = joined.copy()
    return build_network(
        traced,
        magic,
        exponents,
        boundary,
        physical,
        stable_reference=stable_reference,
    )


def build_network(
    traced: TracePairingKernel,
    magic: PhaseTerms,
    exponents: list[int],
    boundary: BoundarySpec,
    physical: int,
    maps: NetworkMaps | None = None,
    stable_reference: bool = False,
) -> CompiledNetwork:
    """``compile_network`` (query_compiler.hpp:460-602) with the traced kernel as
    input.  ``phase_dimension``/``fixed_source.terms`` follow TracePreparation
    (query_compiler.hpp:90-116): the magic masks' image-basis rank and the
    signed-exponent phase counter over the magic rows."""
    network = CompiledNetwork()
    network.boundary = boundary
    network.physical = physical
    network.magic = [(Bits(a), c) for a, c in magic]
    network.traced = traced.copy()
    tensor = network.traced.clifford
    network.input_dimension = tensor.n
    for j in range(len(boundary.events)):
        network.reference_outcomes.append(tensor.boundary[len(boundary.keep) + j][1])
    network.restricted = network.traced.copy()
    if not tensor.zero:
        network.maps = maps if maps is not None else NetworkMaps(
            tensor, network.traced.bra, network.traced.ket, network.magic, len(boundary.keep)
        )
        network.event_support = network.maps.events
        m = network.maps
        r = network.restricted
        r.clifford.n = len(m.events.factor.kernel)
        r.clifford.linear = [mod4(v) for v in m.restricted.linear]
        r.clifford.upper = [Bits(u) for u in m.restricted.upper]
        delta = Bits(0)
        for j in range(tensor.n):
            if mod4(tensor.linear[j] - m.linear[j]):
                delta.set(j)
        mapped = xors(m.events.dual, delta)
        for j in mapped.indices():
            r.clifford.linear[j] = mod4(r.clifford.linear[j] + 2)
        r.clifford.boundary = r.clifford.boundary[: len(boundary.keep)]
        r.clifford.output_count = len(boundary.keep)

        def restrict_rows(rows: PhaseTerms, mapped_rows: list[Bits]) -> None:
            for j in range(len(rows)):
                rows[j] = (mapped_rows[j], rows[j][1])

        restrict_rows(r.clifford.boundary, m.restricted_forms)
        restrict_rows(r.bra, m.restricted_bra)
        restrict_rows(r.ket, m.restricted_ket)
    else:
        network.event_support = TraceFactor([Bits(0) for _ in boundary.events], tensor.n)
    network.reference_exponents = list(exponents)
    # phase_dimension = side.phase_axes: the bra/ket phase-row count of the
    # preparation (TracePreparation: axes = image basis of the magic slot
    # columns; magic rows and side.phase are masks over that space).
    network.phase_dimension = len(network.traced.bra) if network.traced.bra else 0
    if len(network.traced.ket) != len(network.traced.bra):
        raise ValueError("traced bra/ket phase-row counts differ")
    network.fixed_source.n = network.phase_dimension
    network.fixed_source.linear = [0] * network.phase_dimension
    network.fixed_source.upper = [Bits(0) for _ in range(network.phase_dimension)]
    counter: dict[Bits, int] = {}
    for j, (row, bit) in enumerate(network.magic):
        counter[row] = mod8(counter.get(row, 0) + exponents[j] * (-1 if bit else 1))
    network.fixed_source.terms = phase_terms(counter)
    if not tensor.zero:
        phases: dict[Bits, int] = {}

        def prepare_phase(coords: PhaseTerms, mapped: list[Bits], offsets: list[int], sign: int) -> None:
            base = Bits(0)
            for j in range(len(coords)):
                if coords[j][1]:
                    base.set(j)
            for j in range(len(network.magic)):
                bit = network.magic[j][1] ^ (network.magic[j][0] & base).parity()
                offsets.append(bit)
                row = mapped[j]
                phases[row] = mod8(phases.get(row, 0) + sign * exponents[j] * (-1 if bit else 1))
                network.phase_constant = mod8(network.phase_constant + sign * exponents[j] * bit)

        prepare_phase(network.traced.bra, network.maps.bra_reduced, network.bra_offsets, -1)
        prepare_phase(network.traced.ket, network.maps.ket_reduced, network.ket_offsets, 1)
        network.fixed_phase = phase_terms(phases)
    algebra: list[ResourceCertificate] = []
    reduced = network.reduce(Frame(), exponents, network.reference_outcomes, absorb=True, prepare_algebra=algebra)
    network.reduction_algebra = algebra
    b = reduced.result.tensor
    network.reference_zero = b.zero
    if not b.zero:
        quotient = phase_quotient(b)
        network.joint = ResourceCertificate(b, phase_resource(b, quotient))
    if reduced.has_source and (network.joint is None or network.joint.term_bound() > 1):
        network.inherited = ResourceCertificate(reduced.source, phase_resource(reduced.source))
    if not b.zero and network.joint is None and network.inherited is None:
        raise RuntimeError("no resource certificate available for the network")
    expand_trace_query(
        reduced, False, joint_reference=network.joint, inherited_reference=network.inherited,
        diagnostics=network.diagnostics,
    )
    if stable_reference and not network.traced.clifford.zero and network.reduction_algebra:
        fixed = network.reduce(Frame(), exponents, network.reference_outcomes, absorb=False)
        ftensor = fixed.result.tensor
        network.joint_fixed_domain = (
            network.joint is not None
            and ftensor.n == network.joint.dimension
            and ftensor.linear == network.joint.linear
            and ftensor.upper == network.joint.upper
            and ftensor.terms == network.joint.terms
            and (
                (network.joint.reference.contraction is not None and network.joint.reference.contraction.matches(ftensor))
                or (network.joint.reference.entry_plans is not None and network.joint.reference.entry_plans.matches(ftensor))
            )
        )
        if not ftensor.zero and not network.joint_fixed_domain:
            network.stable_pairing = ResourceCertificate(
                ftensor, phase_resource(ftensor, network.reduction_algebra[0].reference.quotient.copy())
            )
    return network
