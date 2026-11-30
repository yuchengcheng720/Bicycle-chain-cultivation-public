# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the file under core/magna/native/:
#   evaluate/resource_certificate.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""The supported phase certificate — CPU reference semantics.

Faithful transcription of magna upstream ``evaluate/resource_certificate.hpp``
(5684747): ``ResourceCertificate`` with ``transport`` (even-delta path,
alternative-quotient path, dimension-change path) and ``term_bound``.
"""
from __future__ import annotations

from .mgbits import Bits
from .mgalgebra import PhaseTerms, mod4, mod8, phase_add_even, phase_terms, PolynomialQuotient
from .mgphase import PhaseResource, PhaseTensor, phase_quotient, resource_entries


class ResourceCertificate:
    def __init__(self, tensor: PhaseTensor, resource: PhaseResource):
        self.dimension = tensor.n
        self.reference = resource  # frozen (entries shared, quotient owned)
        self.terms: PhaseTerms = [(Bits(a), c) for a, c in tensor.terms]
        self.linear = list(tensor.linear)
        self.upper = [Bits(u) for u in tensor.upper]

    def transport(
        self, actual: PhaseTensor, prepared_only: bool = False
    ) -> PhaseResource | None:
        """magna ``ResourceCertificate::transport`` (resource_certificate.hpp:23-85)."""
        if len(actual.linear) != actual.n or len(actual.upper) != actual.n:
            raise ValueError("phase quadratic dimensions")
        if actual.n != self.dimension:
            if self.reference.quotient.axes:
                return None
            for _, c in actual.terms:
                if c & 1:
                    return None
            resource = self.reference.copy()
            q = resource.quotient
            q.linear = list(actual.linear)
            q.upper = [Bits(u) for u in actual.upper]
            phase_add_even(q.linear, q.upper, actual.terms)
            resource.constant_mod8 = actual.constant
            return resource
        quotient = self.reference.quotient.copy()
        increments: PhaseTerms = []
        even = True
        if actual.terms != self.terms:
            difference: dict[Bits, int] = {}
            for a, c in actual.terms:
                difference[a] = mod8(difference.get(a, 0) + c)
            for a, c in self.terms:
                difference[a] = mod8(difference.get(a, 0) - c)
            increments = phase_terms(difference)
            for _, c in increments:
                even = even and not (c & 1)
        if even:
            for j in range(self.dimension):
                quotient.linear[j] = mod4(quotient.linear[j] + actual.linear[j] - self.linear[j])
                quotient.upper[j] ^= actual.upper[j] ^ self.upper[j]
            phase_add_even(quotient.linear, quotient.upper, increments)
        else:
            if prepared_only:
                return None
            quotient = phase_quotient(actual)
            if (
                quotient.axes != self.reference.quotient.axes
                or quotient.core != self.reference.quotient.core
                or quotient.lifts != self.reference.quotient.lifts
            ):
                return None
        resource = self.reference.copy()
        resource.quotient = quotient
        resource.constant_mod8 = actual.constant
        return resource

    def term_bound(self) -> int:
        return len(resource_entries(self.reference))
