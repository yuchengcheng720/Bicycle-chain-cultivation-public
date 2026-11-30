# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the files under core/magna/native/:
#   evaluate/phase_quotient.hpp
#   foundation/stabilizer.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Phase polynomials over GF(2) and their P3 quotient — CPU reference semantics.

Faithful transcription of magna upstream ``evaluate/phase_quotient.hpp`` and
the quadratic helpers of ``foundation/stabilizer.hpp`` (5684747):

* ``qvalue``           (stabilizer.hpp:17-24)
* ``restrict_q``       (stabilizer.hpp:30-52)
* ``phase_add_even``   (phase_quotient.hpp:82-161; the big tiled path computes
  exactly the same result — the small path semantics are implemented here)
* ``phase_image_basis``/``phase_right_inverse``/``phase_trilinear_rows``/
  ``phase_section_core``/``phase_polynomial_template``/``polynomial_quotient``
"""
from __future__ import annotations

from .mgbits import Bits, unit, xors, transpose

PhaseTerms = list[tuple[Bits, int]]


def mod4(x: int) -> int:
    return x & 3


def mod8(x: int) -> int:
    return x & 7


def phase_terms(counter: dict[Bits, int]) -> PhaseTerms:
    """Sorted (numeric Bits order) non-empty masks with nonzero mod-8 value."""
    out = []
    for a in sorted(counter, key=lambda b: (b.w.size, [int(x) for x in reversed(b.w.tolist())])):
        v = mod8(counter[a])
        if not a.empty() and v:
            out.append((a, v))
    return out


def qvalue(x: Bits, l: list[int], b: list[Bits]) -> int:
    """q = sum_{j in x} (l[j] + 2*parity(b[j] & x))  (mod 4)."""
    q = 0
    for j in x.indices():
        if j >= len(l) or j >= len(b):
            raise ValueError("quadratic coordinate outside dimension")
        q = mod4(q + l[j] + 2 * b[j].parity_and(x))
    return q


class Quadratic:
    __slots__ = ("constant", "linear", "upper")

    def __init__(self, constant: int = 0, linear: list[int] | None = None, upper: list[Bits] | None = None):
        self.constant = constant
        self.linear = linear if linear is not None else []
        self.upper = upper if upper is not None else []

    def copy(self) -> "Quadratic":
        return Quadratic(self.constant, list(self.linear), [Bits(r) for r in self.upper])

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Quadratic)
            and self.constant == other.constant
            and self.linear == other.linear
            and self.upper == other.upper
        )


def restrict_q(l: list[int], b: list[Bits], shift: Bits, basis: list[Bits], track_constant: bool = True) -> Quadratic:
    """magna ``restrict_q`` (stabilizer.hpp:30-52)."""
    n = len(l)
    polar = [Bits(r) for r in b]
    for j in range(n):
        if l[j] & 1:
            polar[j].set(j)
        for k in b[j].indices():
            polar[k].set(j)
    q = Quadratic()
    q.constant = qvalue(shift, l, b) if track_constant else 0
    dual = transpose(basis, n)
    for j in range(len(basis)):
        image = xors(polar, basis[j])
        q.linear.append(mod4(qvalue(basis[j], l, b) + 2 * image.parity_and(shift)))
        row = xors(dual, image)
        # clear bits <= j (keep strictly above j)
        row = row.above(j)
        q.upper.append(row)
    return q


def phase_add_even(linear: list[int], upper: list[Bits], terms: PhaseTerms) -> None:
    """magna ``phase_add_even`` — small-path semantics (exact for all sizes)."""
    for a, value in terms:
        if value & 1:
            raise ValueError("Clifford update must be even")
        if a.size() > len(linear) or a.size() > len(upper):
            raise ValueError("phase dimension")
        c = mod8(value) // 2
        if not c:
            continue
        for j in a.indices():
            linear[j] = mod4(linear[j] + c)
            if (c & 1) and j + 1 < a.size():
                upper[j].xor_above(a, j)


def phase_image_basis(rows: list[Bits]) -> list[Bits]:
    pivots: dict[int, Bits] = {}
    out: list[Bits] = []
    for original in rows:
        a = Bits(original)
        while not a.empty():
            j = a.size() - 1
            if j not in pivots:
                pivots[j] = a
                out.append(original)
                break
            a ^= pivots[j]
    return out


def phase_trilinear_rows(n: int, terms: PhaseTerms) -> dict[tuple[int, int], Bits]:
    """Sparse rows of the phase trilinear form (phase_quotient.hpp:43-56)."""
    rows: dict[tuple[int, int], Bits] = {}

    def xor_row(key, mask: Bits):
        if key in rows:
            rows[key] ^= mask
            if rows[key].empty():
                del rows[key]
        else:
            rows[key] = Bits(mask)

    for a, c in terms:
        if a.size() > n:
            raise ValueError("phase mask outside dimension")
        if not (c & 1):
            continue
        js = a.indices()
        for p in range(len(js)):
            for q in range(p, len(js)):
                xor_row((js[p], js[q]), a)
    return rows


def phase_right_inverse(rows: list[Bits], n: int) -> list[Bits]:
    """magna ``phase_right_inverse`` (phase_quotient.hpp:57-81)."""
    r = len(rows)
    k = 0
    mat = [Bits(row) for row in rows]
    rhs = [unit(j) for j in range(r)]
    pivots: list[int] = []
    for p in range(n):
        if k == r:
            break
        q = k
        while q < r and not mat[q].bit(p):
            q += 1
        if q == r:
            continue
        mat[k], mat[q] = mat[q], mat[k]
        rhs[k], rhs[q] = rhs[q], rhs[k]
        for i in range(r):
            if i != k and mat[i].bit(p):
                mat[i] ^= mat[k]
                rhs[i] ^= rhs[k]
        pivots.append(p)
        k += 1
    if k != r:
        raise ValueError("phase right inverse requires independent rows")
    cols = [Bits(0) for _ in range(r)]
    for j in range(r):
        for i in rhs[j].indices():
            cols[i].set(pivots[j])
    return cols


def phase_section_core(n: int, odd: PhaseTerms, lifts: list[Bits]) -> PhaseTerms:
    """magna ``phase_section_core`` (phase_quotient.hpp:170-195)."""
    dual = transpose(lifts, n)
    projected = [(xors(dual, a), 1) for a, _ in odd]
    trilinear = phase_trilinear_rows(len(lifts), projected)
    core: dict[Bits, int] = {}

    def monomial(js: list[int]):
        for sub in range(1, 1 << len(js)):
            mask = Bits(0)
            for j in range(len(js)):
                if (sub >> j) & 1:
                    mask.set(js[j])
            core[mask] = mod8(core.get(mask, 0) + (1 if mask.count() & 1 else -1))

    for (i, j), row in sorted(trilinear.items()):
        if i == j:
            if row.bit(i):
                monomial([i])
            for k in row.above(i).indices():
                monomial([i, k])
        else:
            for k in row.above(j).indices():
                monomial([i, j, k])
    return phase_terms(core)


class PolynomialQuotient:
    __slots__ = ("axes", "core", "linear", "upper", "lifts")

    def __init__(self):
        self.axes: list[Bits] = []
        self.core: PhaseTerms = []
        self.linear: list[int] = []
        self.upper: list[Bits] = []
        self.lifts: list[Bits] = []

    def copy(self) -> "PolynomialQuotient":
        q = PolynomialQuotient()
        q.axes = [Bits(a) for a in self.axes]
        q.core = [(Bits(a), c) for a, c in self.core]
        q.linear = list(self.linear)
        q.upper = [Bits(u) for u in self.upper]
        q.lifts = [Bits(l) for l in self.lifts]
        return q


def phase_polynomial_template(n: int, odd: PhaseTerms) -> PolynomialQuotient:
    """magna ``phase_polynomial_template`` (phase_quotient.hpp:196-230)."""
    trilinear = phase_trilinear_rows(n, odd)
    rows = [row for _, row in sorted(trilinear.items())]
    q = PolynomialQuotient()
    q.axes = phase_image_basis(rows)
    q.lifts = phase_right_inverse(q.axes, n)
    q.core = phase_section_core(n, odd, q.lifts)
    residual: dict[Bits, int] = {a: 1 for a, _ in odd}
    for a, c in q.core:
        b = xors(q.axes, a)
        residual[b] = mod8(residual.get(b, 0) - c)
    linear = [0] * n
    pairs: dict[tuple[int, int], int] = {}
    for a, c in residual.items():
        if a.empty():
            continue
        js = a.indices()
        for j in js:
            linear[j] = mod8(linear[j] + c)
        for i in range(len(js)):
            for j in range(i + 1, len(js)):
                pairs[(js[i], js[j])] = mod8(pairs.get((js[i], js[j]), 0) - 2 * c)
    q.upper = [Bits(0) for _ in range(n)]
    ql = []
    for c in linear:
        if c & 1:
            raise AssertionError("odd linear coefficient in section residual")
        ql.append(c // 2)
    q.linear = ql
    for (i, j), c in sorted(pairs.items()):
        if c % 4:
            raise AssertionError("non-multiple-of-4 pair coefficient")
        if c:
            q.upper[i].set(j)
    return q


def single_phase_template(n: int, odd: PhaseTerms) -> PolynomialQuotient:
    """magna ``single_phase_template`` (single_trace.hpp:90-105)."""
    masks = [a for a, _ in odd]
    q = PolynomialQuotient()
    q.axes = phase_image_basis(masks)
    form = phase_trilinear_rows(n, odd)
    rows = [row for _, row in sorted(form.items())]
    if len(phase_image_basis(rows)) < len(q.axes):
        return polynomial_quotient(n, odd)
    q.lifts = phase_right_inverse(q.axes, n)
    dual = transpose(q.lifts, n)
    for a in masks:
        q.core.append((xors(dual, a), 1))
    q.linear = [0] * n
    q.upper = [Bits(0) for _ in range(n)]
    return q


def polynomial_quotient(n: int, input_terms: PhaseTerms) -> PolynomialQuotient:
    """magna ``polynomial_quotient`` (phase_quotient.hpp:269-282)."""
    combined: dict[Bits, int] = {}
    for a, c in input_terms:
        combined[a] = mod8(combined.get(a, 0) + mod8(c))
    odd: PhaseTerms = []
    even: PhaseTerms = []
    for a, c in phase_terms(combined):
        if a.size() > n:
            raise ValueError("phase mask outside dimension")
        if c & 1:
            odd.append((a, 1))
        if c - (c & 1):
            even.append((a, c - (c & 1)))
    q = phase_polynomial_template(n, odd)
    phase_add_even(q.linear, q.upper, even)
    return q


def column_change(cols: list[Bits]) -> list[Bits]:
    """magna ``column_change`` (stabilizer.hpp:383-403)."""
    piv: dict[int, tuple[Bits, Bits]] = {}
    visible: list[Bits] = []
    hidden: list[Bits] = []
    for j, col in enumerate(cols):
        c = Bits(col)
        b = unit(j)
        while not c.empty():
            p = c.size() - 1
            if p not in piv:
                piv[p] = (c, b)
                visible.append(unit(j))
                break
            c ^= piv[p][0]
            b ^= piv[p][1]
        if c.empty():
            hidden.append(b)
    return visible + hidden
