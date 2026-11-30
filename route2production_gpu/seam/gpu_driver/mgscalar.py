# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the file under core/magna/native/:
#   foundation/scalar.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Exact scalars in Z[omega, 1/2] with omega = exp(i pi / 4).

Int64 fast path of magna ``foundation/scalar.hpp`` (upstream 5684747).  A Scalar
is (c0..c3, power) meaning (c0 + c1*w + c2*w^2 + c3*w^3) * 2**power.  The
int64 path is safe because per-coefficient magnitudes are asserted < 2**40 and accumulated sums <= 2**52 (theoretical worst bound
2**24 per query; error synthesis multiplies two bounded scalars).

Host arithmetic (add/mul/normalize) is EXACT python int and never aborts on
magnitude: exponent alignment can legitimately carry coefficients past 2**40
or even 2**63 when acceptance and fidelity-mass exponents differ widely; an
abort there would let one draw abort a whole run. The CUDA sampler of magna
PR #5 (https://github.com/itpyi/magna/pull/5) follows the same rule: no draw
can fail on coefficient size.
The 2**40 bound is a *boundary* bound, enforced only where scalars cross into
int64 tensors/npz (Scalar.checked / torch_engine.tensors_to_scalars).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MAX_COEFF = 1 << 40  # int64 export assertion bound (boundary check only)
_SQRT2 = math.sqrt(2.0)


def _mod8(x: int) -> int:
    return x & 7


@dataclass
class Scalar:
    c: tuple[int, int, int, int] = (0, 0, 0, 0)
    power: int = 0

    # -- predicates ---------------------------------------------------------
    def zero(self) -> bool:
        return not any(self.c)

    def checked(self) -> "Scalar":
        """Boundary check (export/tensor crossing), NOT used by arithmetic:
        mgscalar host ops do not call it (see __add__)."""
        for v in self.c:
            if abs(v) >= MAX_COEFF:
                raise OverflowError(
                    f"Z[omega] coefficient |{v}| >= 2^40: int64 fast path unsafe (host fallback required)"
                )
        return self

    # -- arithmetic ---------------------------------------------------------
    def conjugate(self) -> "Scalar":
        return Scalar((self.c[0], -self.c[3], -self.c[2], -self.c[1]), self.power)

    def __add__(self, other: "Scalar") -> "Scalar":
        # Exponent alignment is exact and must NEVER abort (the same rule as
        # magna PR #5, https://github.com/itpyi/magna/pull/5). Python ints are
        # unbounded, so shifting onto the common 2-power cannot overflow; a
        # "coefficient >= 2^40 -> raise" here would let one draw abort a whole
        # run (acceptance 1/2 minus fidelity mass 2^-36 aligns to a 2^35-scale
        # coefficient; any larger exponent gap would abort and lose every
        # finished chunk). The 2^40 export bound is enforced only where values
        # cross into int64 tensors/npz (Scalar.checked, tensors_to_scalars).
        power = min(self.power, other.power)
        c = tuple(
            (self.c[j] << (self.power - power)) + (other.c[j] << (other.power - power))
            for j in range(4)
        )
        return _normalize(c, power)

    def __sub__(self, other: "Scalar") -> "Scalar":
        return self + Scalar(tuple(-v for v in other.c), other.power)

    def __neg__(self) -> "Scalar":
        return Scalar(tuple(-v for v in self.c), self.power)

    def __mul__(self, other: "Scalar") -> "Scalar":
        c = [0, 0, 0, 0]
        for i in range(4):
            for j in range(4):
                t = self.c[i] * other.c[j]
                if i + j >= 4:
                    t = -t
                c[(i + j) % 4] += t
        return _normalize(tuple(c), self.power + other.power)

    def scale(self, v: int) -> "Scalar":
        return _normalize(tuple(v * x for x in self.c), self.power)

    def real_sign(self) -> int:
        """magna ``real_sign`` (scalar.hpp:193-202)."""
        a, b = self.c[0], self.c[1]
        if self.c[2] != 0 or self.c[1] != -self.c[3]:
            raise ValueError("probability is not exactly real")
        if a == 0:
            return 0 if b == 0 else (-1 if b < 0 else 1)
        if b == 0:
            return -1 if a < 0 else 1
        if (a < 0) == (b < 0):
            return -1 if a < 0 else 1
        # magna: cmp(a^2, (b^2).shift(1))  ==  compare a^2 vs 2 b^2
        lhs = a * a
        rhs = 2 * b * b
        if lhs == rhs:
            return 0
        gt = lhs > rhs
        return (-1 if a < 0 else 1) if gt else (-1 if b < 0 else 1)

    def floats(self) -> tuple[float, int]:
        """(mantissa float, 2-exponent) for host-side reporting only."""
        value = self.c[0] + self.c[1] * _W + self.c[2] * _W2 + self.c[3] * _W3
        return float(value), self.power

    def real_float_rationalized(self) -> float:
        """BACKUP ONLY (see sqrt2_rationalized): float value of an exactly-real
        scalar via the sqrt(2) rationalization identity.  For an exactly-real
        scalar (c2 == 0, c1 == -c3) the value is c0 + c1*sqrt(2), scaled by
        2**power.  Same rounding warning as sqrt2_rationalized: CHANGES floating
        rounding, MUST NOT be enabled in bitwise/native reconciliation paths."""
        if self.c[2] != 0 or self.c[1] != -self.c[3]:
            raise ValueError("probability is not exactly real")
        return math.ldexp(sqrt2_rationalized(self.c[0], self.c[1]), self.power)

    def key(self) -> tuple:
        return (self.c, self.power)


def _normalize(c: tuple[int, int, int, int], power: int) -> Scalar:
    """magna ``Scalar::normalize``: factor out common powers of two.

    No magnitude abort here (see ``Scalar.__add__``): host
    arithmetic is exact python int, so a heavily aligned sum simply carries wide
    coefficients plus a (possibly negative) 2-power -- that value is exactly
    representable and must not raise.  The int64/2^40 boundary bound is asserted
    only where scalars cross into tensors/npz (Scalar.checked /
    torch_engine.tensors_to_scalars / npz writers)."""
    shift = 1 << 62
    for v in c:
        if v:
            tz = (abs(v) & -abs(v)).bit_length() - 1
            shift = min(shift, tz)
    if shift == 1 << 62:
        return Scalar((0, 0, 0, 0), 0)
    if shift == 0:
        return Scalar(c, power)
    return Scalar(tuple(v >> shift for v in c), power + shift)


def sqrt2_rationalized(a: int, b: int) -> float:
    """float(a + b*sqrt(2)) via the rationalization identity -- BACKUP PATH, NOT ENABLED.

    Identity: for a, b of OPPOSITE sign, a + b*sqrt(2) = (a**2 - 2*b**2)/(a - b*sqrt(2)).
    The numerator a**2 - 2*b**2 is an exact integer (python bigint: exact at any
    magnitude; in the C++/int64 setting keeping that product in-range is exactly
    where a 2**31 rejection arose in magna PR #5,
    https://github.com/itpyi/magna/pull/5).  With opposite signs the denominator has no cancellation, so one
    float division stays near-correctly-rounded precisely in the heavy
    cancellation regime where float(a) + float(b)*sqrt(2) loses most of its bits.

    WARNING -- this CHANGES floating rounding: results are not bit-identical to
    the naive/native conversion, so it MUST NOT be enabled in any bitwise or
    native reconciliation path (bitwise comparisons against the native core, or the
    streamed comparisons of the sampling paths);
    those keep the native Z[omega]->float conversion.  Backup only, for future
    large-batch device-side statistics in the heavy-cancellation regime."""
    if a == 0 or b == 0 or (a < 0) == (b < 0):
        # Outside the opposite-sign regime the identity brings no accuracy
        # benefit; take the naive form so the helper is total.
        return float(a) + float(b) * _SQRT2
    return (a * a - 2 * b * b) / (float(a) - float(b) * _SQRT2)


# omega = exp(i*pi/4): 1, w, w^2 = i, w^3 = (-1+i)/sqrt(2)
import cmath

_W = cmath.exp(1j * cmath.pi / 4)
_W2 = _W * _W
_W3 = _W * _W2


def omega(phase: int, power_sqrt2: int) -> Scalar:
    """magna ``omega(phase, power_sqrt2)`` (scalar.hpp:180-192)."""
    phase = _mod8(phase)
    r = Scalar(
        tuple(1 if j == phase % 4 else 0 for j in range(4)) if phase < 4 else tuple(-1 if j == phase % 4 else 0 for j in range(4)),
        (power_sqrt2 - (power_sqrt2 & 1)) // 2,
    )
    if power_sqrt2 & 1:
        # multiply by (w - w^3) = sqrt(2)
        s = Scalar((0, 1, 0, -1), 0)
        r = r * s
    return r


