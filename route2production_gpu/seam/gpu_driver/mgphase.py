# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the files under core/magna/native/:
#   evaluate/phase_tensor.hpp
#   evaluate/phase.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Stabilizer decompositions of phase tensors — CPU reference semantics.

Faithful transcription of magna upstream ``evaluate/phase_tensor.hpp`` and
``evaluate/phase.hpp`` (5684747): PhaseTensor, phase_quotient(t),
canonicalize_phase, absorb_phase, PhaseResource (Walsh + database-product
paths), prepare_phase_contraction / prepare_phase_entry_plans, phase_states
(all three paths), PhaseContraction / PhaseEntryPlans pullbacks.
"""
from __future__ import annotations

from .mgbits import Bits, Factor, unit, xors, transpose
from .mgalgebra import (
    PhaseTerms,
    mod4,
    mod8,
    phase_add_even,
    phase_terms,
    phase_image_basis,
    phase_right_inverse,
    polynomial_quotient,
    PolynomialQuotient,
    Quadratic,
    qvalue,
    restrict_q,
    column_change,
)
from .mgcontraction import CliffordContraction, contract, Ket


class PhaseTensor:
    __slots__ = ("n", "linear", "upper", "terms", "constant", "power", "boundary", "output_count", "zero")

    def __init__(self):
        self.n = 0
        self.linear: list[int] = []
        self.upper: list[Bits] = []
        self.terms: PhaseTerms = []
        self.constant = 0
        self.power = 0
        self.boundary: PhaseTerms = []  # list of (mask, offset_bit)
        self.output_count = 0
        self.zero = False

    def copy(self) -> "PhaseTensor":
        t = PhaseTensor()
        t.n = self.n
        t.linear = list(self.linear)
        t.upper = [Bits(u) for u in self.upper]
        t.terms = [(Bits(a), c) for a, c in self.terms]
        t.constant = self.constant
        t.power = self.power
        t.boundary = [(Bits(a), b) for a, b in self.boundary]
        t.output_count = self.output_count
        t.zero = self.zero
        return t


def phase_quotient(t: PhaseTensor) -> PolynomialQuotient:
    """magna ``phase_quotient(PhaseTensor)`` (phase_tensor.hpp:29-37)."""
    if len(t.linear) != t.n or len(t.upper) != t.n:
        raise ValueError("phase quadratic dimensions")
    q = polynomial_quotient(t.n, t.terms)
    for j in range(t.n):
        q.linear[j] = mod4(q.linear[j] + t.linear[j])
        q.upper[j] ^= t.upper[j]
    return q


def canonicalize_phase(t: PhaseTensor) -> PhaseTensor:
    """magna ``canonicalize_phase`` (phase_tensor.hpp:38-63, certificates=False)."""
    if t.zero:
        return t
    rows: list[Bits] = []
    for a, _ in t.boundary:
        rows.append(Bits(a))
    identity = [unit(j) for j in range(t.n)]
    rows = rows + identity
    rows = phase_image_basis(rows)
    if rows == identity:
        return t
    lifts = phase_right_inverse(rows, t.n)
    dual = transpose(lifts, t.n)
    q = restrict_q(t.linear, t.upper, Bits(0), lifts)
    counter: dict[Bits, int] = {}
    for a, c in t.terms:
        mapped = xors(dual, a)
        counter[mapped] = mod8(counter.get(mapped, 0) + c)
    t.terms = phase_terms(counter)
    t.boundary = [(xors(dual, a), b) for a, b in t.boundary]
    t.linear = q.linear
    t.upper = q.upper
    t.constant = mod8(t.constant + 2 * q.constant)
    return t


# --------------------------------------------------------------------------------------
# Phase resources
# --------------------------------------------------------------------------------------
class PhaseEntryTerm:
    __slots__ = ("coefficient", "constraints", "parities")

    def __init__(self, coefficient, constraints: PhaseTerms, parities: PhaseTerms):
        from .mgscalar import Scalar

        self.coefficient: Scalar = coefficient  # type: ignore[name-defined]
        self.constraints = constraints
        self.parities = parities


class PhaseContraction:
    """magna ``PhaseContraction`` (phase.hpp:79-111)."""

    def __init__(self):
        self.dimension = 0
        self.rows: list[Bits] = []
        self.change: list[Bits] = []
        self.columns: list[Bits] = []
        self.axes: list[Bits] = []
        self.reference = Quadratic()
        self.pulled_reference = Quadratic()
        self.clifford = CliffordContraction()

    def matches(self, tensor: PhaseTensor) -> bool:
        if tensor.n != self.dimension or len(tensor.boundary) != len(self.rows):
            return False
        for j in range(len(self.rows)):
            if self.rows[j] != tensor.boundary[j][0]:
                return False
        return True

    def pullback(self, linear: list[int], upper: list[Bits]) -> Quadratic:
        if upper == self.reference.upper:
            signs = Bits(0)
            even = True
            for j in range(len(linear)):
                delta = mod4(linear[j] - self.reference.linear[j])
                if delta & 1:
                    even = False
                    break
                if delta == 2:
                    signs.set(j)
            if even:
                result = self.pulled_reference.copy()
                for j in range(len(self.change)):
                    result.linear[j] = mod4(result.linear[j] + 2 * self.change[j].parity_and(signs))
                return result
        return restrict_q(linear, upper, Bits(0), self.change)


class PhaseEntryPlan:
    __slots__ = ("shift", "base", "columns", "reference", "group", "clifford", "zero")

    def __init__(self):
        self.shift = Bits(0)
        self.base = Bits(0)
        self.columns: list[Bits] = []
        self.reference = Quadratic()
        self.group = 0
        self.clifford = CliffordContraction()
        self.zero = False


class PhaseEntryPlans:
    def __init__(self):
        self.dimension = 0
        self.rows: list[Bits] = []
        self.entries: list[PhaseEntryPlan] = []
        self.reference = Quadratic()
        self.changes: list[list[Bits]] = []

    def matches(self, t: PhaseTensor) -> bool:
        if t.n != self.dimension or len(t.boundary) != len(self.rows):
            return False
        for j in range(len(self.rows)):
            if self.rows[j] != t.boundary[j][0]:
                return False
        return True


class PhaseResource:
    def __init__(self):
        self.quotient = PolynomialQuotient()
        self.core_phase_mod8: list[int] = []
        self.entries: list[PhaseEntryTerm] = []
        self.contraction: PhaseContraction | None = None
        self.entry_plans: PhaseEntryPlans | None = None
        self.database_hit = False
        self.database_product = False
        self.constructive_terms = 0
        self.amplitude_denominator_power = 0
        self.constant_mod8 = 0

    def copy(self) -> "PhaseResource":
        r = PhaseResource()
        r.quotient = self.quotient.copy()
        r.core_phase_mod8 = list(self.core_phase_mod8)
        r.entries = self.entries  # shared (immutable in magna's usage via prepared_entries)
        r.contraction = self.contraction
        r.entry_plans = self.entry_plans
        r.database_hit = self.database_hit
        r.database_product = self.database_product
        r.constructive_terms = self.constructive_terms
        r.amplitude_denominator_power = self.amplitude_denominator_power
        r.constant_mod8 = self.constant_mod8
        return r


def prepare_phase_entry_plans(t: PhaseTensor, resource: PhaseResource) -> None:
    """magna ``prepare_phase_entry_plans`` (phase.hpp:181-235), budget checks omitted."""
    entries = resource.entries
    plans = PhaseEntryPlans()
    plans.dimension = t.n
    plans.reference = Quadratic(0, list(resource.quotient.linear), [Bits(u) for u in resource.quotient.upper])
    for row, _ in t.boundary:
        plans.rows.append(Bits(row))
    columns = transpose(plans.rows, t.n)
    for entry in entries:
        p = PhaseEntryPlan()
        constraints: list[Bits] = []
        change: list[Bits] = []
        rhs = Bits(0)
        for j in range(len(entry.constraints)):
            constraints.append(xors(resource.quotient.axes, entry.constraints[j][0]))
            if entry.constraints[j][1]:
                rhs.set(j)
        f = Factor(constraints, t.n)
        p.zero = not f.consistent(rhs)
        if not p.zero:
            p.shift = f.solve(rhs)
            p.base = xors(columns, p.shift)
            supported = [xors(columns, axis) for axis in f.kernel]
            for axis in column_change(supported):
                change.append(xors(f.kernel, axis))
                p.columns.append(xors(supported, axis))
            linear = [0] * t.n
            upper = [Bits(0) for _ in range(t.n)]
            increments: PhaseTerms = []
            for mask, c in entry.parities:
                increments.append((xors(resource.quotient.axes, mask), 2 * mod4(c)))
            phase_add_even(linear, upper, increments)
            fixed = restrict_q(linear, upper, p.shift, change)
            q = restrict_q(resource.quotient.linear, resource.quotient.upper, p.shift, change)
            for j in range(len(q.linear)):
                q.linear[j] = mod4(q.linear[j] + fixed.linear[j])
                q.upper[j] ^= fixed.upper[j]
            q.constant = mod4(q.constant + fixed.constant)
            p.reference = q
            if change in plans.changes:
                p.group = plans.changes.index(change)
            else:
                plans.changes.append(change)
                p.group = len(plans.changes) - 1
            p.clifford = CliffordContraction(p.columns, q)
        plans.entries.append(p)
    resource.entry_plans = plans


def prepare_phase_contraction(tensor: PhaseTensor, resource: PhaseResource) -> None:
    """magna ``prepare_phase_contraction`` (phase.hpp:236-282), budget checks omitted."""
    entries = resource.entries
    if tensor.zero or not entries:
        return
    for entry in entries:
        if entry.constraints:
            try:
                prepare_phase_entry_plans(tensor, resource)
            except Exception:
                pass
            return
        for _, coefficient in entry.parities:
            if coefficient & 1:
                return
    plan = PhaseContraction()
    plan.dimension = tensor.n
    for mask, _ in tensor.boundary:
        plan.rows.append(Bits(mask))
    columns = transpose(plan.rows, tensor.n)
    plan.change = column_change(columns)
    plan.columns = [xors(columns, v) for v in plan.change]
    dual = transpose(plan.change, tensor.n)
    for axis in resource.quotient.axes:
        plan.axes.append(xors(dual, axis))
    plan.reference = Quadratic(0, list(resource.quotient.linear), [Bits(u) for u in resource.quotient.upper])
    plan.pulled_reference = restrict_q(plan.reference.linear, plan.reference.upper, Bits(0), plan.change)
    plan.clifford = CliffordContraction(plan.columns, plan.pulled_reference)
    resource.contraction = plan


def phase_resource(t: PhaseTensor, quotient: PolynomialQuotient | None = None) -> PhaseResource:
    """magna ``phase_resource`` (phase.hpp:422-536) — Walsh path + rank-0/2-bit product
    path.  The general database and injection-candidate paths are not exported by
    route2 (database empty); the Walsh path is the exact fallback for any core.
    Budget checks are omitted (the CPU reference is exact)."""
    if quotient is None:
        quotient = phase_quotient(t)
    d = PhaseResource()
    d.constant_mod8 = t.constant
    d.quotient = quotient
    r = len(d.quotient.axes)
    if r > 20:
        raise ValueError("phase coordinates exceed the CPU reference rank budget (2^r table)")
    count = 1 << r
    d.core_phase_mod8 = [0] * count
    for x in range(count):
        acc = 0
        xb = Bits(x)
        for a, c in d.quotient.core:
            if (a & xb).parity():
                acc = mod8(acc + c)
        d.core_phase_mod8[x] = acc
    # database: empty in production route2.  magna's product special case
    # (core == popcount) keeps the unit entry only when the per-2-bit component
    # lookup succeeds — with an empty database that is only rank 0.
    product = all(d.core_phase_mod8[x] == (bin(x).count("1") % 8) for x in range(count))
    if product:
        if r == 0:
            identity = PhaseEntryTerm(_scalar_one(), [], [])
            d.entries.append(identity)
            d.database_hit = True
            d.database_product = True
        # r > 0 with an empty database: magna pushes the unit entry, fails the
        # first component lookup, clears and falls through to the Walsh path.
    if not d.database_hit:
        coefficients = [[0] * 4 for _ in range(count)]
        for x in range(count):
            e = d.core_phase_mod8[x]
            coefficients[x][e % 4] = 1 if e < 4 else -1
        stride = 1
        while stride < count:
            for base in range(0, count, 2 * stride):
                for j in range(base, base + stride):
                    a = [v for v in coefficients[j]]
                    b = [v for v in coefficients[j + stride]]
                    for k2 in range(4):
                        coefficients[j][k2] = a[k2] + b[k2]
                        coefficients[j + stride][k2] = a[k2] - b[k2]
            stride *= 2
        d.amplitude_denominator_power = r
        for x in range(count):
            c = _make_scalar(tuple(coefficients[x]), -r)
            if not c.zero():
                term = PhaseEntryTerm(c, [], [(Bits(x), 2)])
                d.entries.append(term)
    prepare_phase_contraction(t, d)
    return d


def _scalar_one():
    from .mgscalar import Scalar

    return Scalar((1, 0, 0, 0), 0)


def _make_scalar(c, power):
    from .mgscalar import _normalize

    return _normalize(c, power)


def resource_entries(resource: PhaseResource) -> list[PhaseEntryTerm]:
    return resource.entries


def phase_states(t: PhaseTensor, d: PhaseResource) -> list[tuple[object, Ket]]:
    """magna ``phase_states`` (phase.hpp:541-679) — all three paths."""
    from .mgscalar import Scalar

    states: list[tuple[object, Ket]] = []
    if t.zero:
        return states
    base = Bits(0)
    if d.contraction is not None and d.contraction.matches(t):
        plan = d.contraction
        quadratic = plan.pullback(d.quotient.linear, d.quotient.upper)
        contraction = plan.clifford
        updated = None
        if not contraction.matches(quadratic):
            updated = CliffordContraction(plan.columns, quadratic)
            contraction = updated
        coupled = Bits(0)
        isolated = Bits(0)
        required = Bits(0)
        for j in range(t.n):
            if not quadratic.upper[j].empty() or (quadratic.linear[j] & 1):
                coupled.set(j)
            coupled |= quadratic.upper[j]
        for j in range(t.n):
            if plan.columns[j].empty() and not coupled.bit(j):
                isolated.set(j)
                if quadratic.linear[j] == 2:
                    required.set(j)
        for j in range(len(t.boundary)):
            if t.boundary[j][1]:
                base.set(j)
        for entry in resource_entries(d):
            character = Bits(0)
            for mask, coefficient in entry.parities:
                if mod4(coefficient) == 2:
                    character ^= xors(plan.axes, mask)
            if (character & isolated) != required:
                continue
            linear = list(quadratic.linear)
            for j in character.indices():
                linear[j] = mod4(linear[j] + 2)
            k = contraction.evaluate(len(t.boundary), base, linear, t.power, t.constant)
            if not k.zero:
                states.append((entry.coefficient, k))
        return states
    if d.entry_plans is not None and d.entry_plans.matches(t):
        for j in range(len(t.boundary)):
            if t.boundary[j][1]:
                base.set(j)
        entries = resource_entries(d)
        plans = d.entry_plans
        linear = [0] * t.n
        upper = [Bits(0) for _ in range(t.n)]
        for j in range(t.n):
            linear[j] = mod4(d.quotient.linear[j] - plans.reference.linear[j])
            upper[j] = d.quotient.upper[j] ^ plans.reference.upper[j]
        polar = [Bits(u) for u in upper]
        for j in range(t.n):
            if linear[j] & 1:
                polar[j].set(j)
            for k in upper[j].indices():
                polar[k].set(j)
        pulled = [restrict_q(linear, upper, Bits(0), change) for change in plans.changes]
        for index in range(len(entries)):
            p = plans.entries[index]
            if p.zero:
                continue
            q = p.reference.copy()
            delta = pulled[p.group]
            shifted = xors(polar, p.shift)
            q.constant = mod4(q.constant + qvalue(p.shift, linear, upper))
            for j in range(len(q.linear)):
                q.linear[j] = mod4(q.linear[j] + delta.linear[j] + 2 * plans.changes[p.group][j].parity_and(shifted))
                q.upper[j] ^= delta.upper[j]
            contraction = p.clifford
            changed = None
            if not contraction.matches(q):
                changed = CliffordContraction(p.columns, q)
                contraction = changed
            k = contraction.evaluate(
                len(t.boundary), base ^ p.base, q.linear, t.power, mod8(t.constant + 2 * q.constant)
            )
            if not k.zero:
                states.append((entries[index].coefficient, k))
        return states
    rows: list[Bits] = []
    for j in range(len(t.boundary)):
        rows.append(t.boundary[j][0])
        if t.boundary[j][1]:
            base.set(j)
    cols = transpose(rows, t.n)
    for entry in resource_entries(d):
        linear = list(d.quotient.linear)
        upper = [Bits(u) for u in d.quotient.upper]
        updates: PhaseTerms = []
        constraints: list[Bits] = []
        rhs = Bits(0)
        for a, c in entry.parities:
            updates.append((xors(d.quotient.axes, a), 2 * mod4(c)))
        phase_add_even(linear, upper, updates)
        for j in range(len(entry.constraints)):
            constraints.append(xors(d.quotient.axes, entry.constraints[j][0]))
            if entry.constraints[j][1]:
                rhs.set(j)
        k = Ket()
        k.width = len(t.boundary)
        k.base = Bits(base)
        k.power = t.power
        k.phase = t.constant
        if not constraints:
            k.columns = [Bits(c) for c in cols]
            k.linear = linear
            k.upper = upper
        else:
            f = Factor(constraints, t.n)
            if not f.consistent(rhs):
                continue
            shift = f.solve(rhs)
            q = restrict_q(linear, upper, shift, f.kernel)
            k.base ^= xors(cols, shift)
            for v in f.kernel:
                k.columns.append(xors(cols, v))
            k.linear = q.linear
            k.upper = q.upper
            k.phase += 2 * q.constant
        k = contract(k)
        if not k.zero:
            states.append((entry.coefficient, k))
    return states


def absorb_phase(
    t: PhaseTensor, algebra=None
) -> PhaseTensor:
    """magna ``absorb_phase`` (phase_tensor.hpp:65-143, certificates=False).

    ``algebra(t, stage) -> PolynomialQuotient | None`` mirrors the reduction
    algebra hook (transport certificate or the all-even fast path).
    """
    stage = 0
    while not t.zero:
        q = algebra(t, stage) if algebra else phase_quotient(t)
        stage += 1
        rows: list[Bits] = []
        base = Bits(0)
        for j in range(len(t.boundary)):
            rows.append(t.boundary[j][0])
            if t.boundary[j][1]:
                base.set(j)
        rows = rows + list(q.axes)
        columns = transpose(rows, t.n)
        change = column_change(columns)
        injective = all(not xors(columns, v).empty() for v in change)
        if injective:
            return canonicalize_phase(t)
        k = Ket()
        k.width = len(rows)
        k.base = base
        k.columns = columns
        k.linear = q.linear
        k.upper = q.upper
        k.power = t.power
        k.phase = t.constant
        k = contract(k)
        if k.zero:
            t.zero = True
            t.n = 0
            t.terms = []
            t.linear = []
            t.upper = []
            t.constant = 0
            t.power = 0
            t.boundary = [(Bits(0), 0) for _ in t.boundary]
            return t
        old_n = t.n
        nb = len(t.boundary)
        t.n = len(k.columns)
        if t.n > old_n:
            raise RuntimeError("contraction increased path dimension")
        forms = transpose(k.columns, k.width)
        magic = forms[nb:]
        offset = k.base.rshift(nb)
        counter: dict[Bits, int] = {}
        t.constant = k.phase
        for a, c0 in q.core:
            mask = xors(magic, a)
            bit = (a & offset).parity()
            counter[mask] = mod8(counter.get(mask, 0) + c0 * (-1 if bit else 1))
            t.constant = mod8(t.constant + c0 * bit)
        t.terms = phase_terms(counter)
        t.linear = k.linear
        t.upper = k.upper
        t.power = k.power
        for j in range(nb):
            t.boundary[j] = (forms[j], k.base.bit(j))
        if t.n == old_n:
            return canonicalize_phase(t)
    return t
