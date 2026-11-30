# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the file under core/magna/native/:
#   foundation/stabilizer.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Exact stabilizer contraction — CPU reference semantics.

Faithful transcription of magna upstream ``foundation/stabilizer.hpp``
(5684747): ``contract_reduced`` (165-238), the precompiled ``CliffordContraction``
(241-382: constructor / matches / support / evaluate) and ``contract`` (404-419).

The pivot rule (``pivot``, stabilizer.hpp:106-124) scans candidate bits from
highest to lowest and keeps the first strictly-smaller degree; degrees are
``|adj[j] & active|`` (the incremental magna counters track exactly this).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .mgbits import Bits, unit
from .mgalgebra import Quadratic, mod4, mod8, restrict_q, column_change, xors


def _pivot(candidates: Bits, degrees: list[int]) -> int:
    p = 0
    degree = 1 << 62
    for j in sorted(candidates.indices(), reverse=True):
        d = degrees[j]
        if d < degree:
            degree = d
            p = j
            if d == 0:
                return p
    return p


def _adj_degree(adj: list[Bits], active: Bits, j: int) -> int:
    return (adj[j] & active).count()


class Ket:
    __slots__ = ("width", "base", "columns", "linear", "upper", "power", "phase", "zero")

    def __init__(self):
        self.width = 0
        self.base = Bits(0)
        self.columns: list[Bits] = []
        self.linear: list[int] = []
        self.upper: list[Bits] = []
        self.power = 0
        self.phase = 0
        self.zero = False

    def copy(self) -> "Ket":
        k = Ket()
        k.width = self.width
        k.base = Bits(self.base)
        k.columns = [Bits(c) for c in self.columns]
        k.linear = list(self.linear)
        k.upper = [Bits(u) for u in self.upper]
        k.power = self.power
        k.phase = self.phase
        k.zero = self.zero
        return k


def contract_reduced(k: Ket, track_global_phase: bool = True) -> Ket:
    """magna ``contract_reduced`` (stabilizer.hpp:165-238)."""
    n = len(k.columns)
    cols = [Bits(c) for c in k.columns]
    l = list(k.linear)
    adj = [Bits(u) for u in k.upper]
    hidden = Bits(0)
    active = Bits(0)
    for j in range(n):
        active.set(j)
    for j in range(n):
        if cols[j].empty():
            hidden.set(j)
        for h in k.upper[j].indices():
            adj[h].set(j)
    while not hidden.empty():
        degrees = [_adj_degree(adj, active, j) for j in range(n)]
        h = _pivot(hidden, degrees)
        lh = l[h]
        active.clear(h)
        hidden.clear(h)
        v = adj[h] & active
        if lh & 1:
            sign = -1 if lh == 1 else 1
            for j in v.indices():
                l[j] = mod4(l[j] + sign)
                _clifford_row_update(adj[j], v, Bits(0), j)
            k.power += 1
            if track_global_phase:
                k.phase += 1 if lh == 1 else -1
            continue
        k.power += 2
        rhs = lh // 2
        if v.empty():
            if rhs:
                k.zero = True
                return k
            continue
        candidates = v & hidden
        if candidates.empty():
            candidates = v
        degrees = [_adj_degree(adj, active, j) for j in range(n)]
        p = _pivot(candidates, degrees)
        active.clear(p)
        if hidden.bit(p):
            hidden.clear(p)
        support = v & active
        neighbors = adj[p] & active
        cp = cols[p]
        lp = l[p]
        if track_global_phase:
            k.phase += 2 * rhs * lp
        if rhs:
            k.base ^= cp
        empty = Bits(0)
        for j in sorted((support | neighbors).indices()):
            sj = support.bit(j)
            nj = neighbors.bit(j)
            l[j] = mod4(l[j] + lp * sj + 2 * sj * nj + 2 * rhs * (nj ^ ((lp & 1) * sj)))
            _clifford_row_update(
                adj[j], support if (nj ^ (sj and (lp & 1))) else empty, neighbors if sj else empty, j
            )
            if sj:
                cols[j] ^= cp
    keep = active.indices()
    upper = _compact_clifford(adj, keep)
    k.columns = [cols[j] for j in keep]
    k.linear = [l[j] for j in keep]
    k.upper = upper
    k.phase = mod8(k.phase) if track_global_phase else 0
    return k


def _clifford_row_update(row: Bits, a: Bits, b: Bits, diagonal: int) -> None:
    """XOR (a^b minus diagonal) into row (magna clifford_row_update; degrees
    recomputed).  NOTE: the native packs a^b — NOT a|b (stabilizer.hpp:137-148)."""
    v = a ^ b
    if v.bit(diagonal):
        v.clear(diagonal)
    row ^= v


def _compact_clifford(adj: list[Bits], keep: list[int]) -> list[Bits]:
    absent = len(keep)
    index = {keep[j]: j for j in range(len(keep))}
    upper: list[Bits] = []
    for j in range(len(keep)):
        row = Bits(0)
        for k in adj[keep[j]].indices():
            p = index.get(k, absent)
            if p > j and p != absent:
                row.set(p)
        upper.append(row)
    return upper


@dataclass
class ContractionStep:
    h: int
    p: int
    odd: bool
    support: Bits
    neighbors: Bits
    column: Bits


class CliffordContraction:
    """Precompiled structural elimination (stabilizer.hpp:241-382)."""

    parity: list[int]
    input_upper: list[Bits]
    columns: list[Bits]
    upper: list[Bits]
    keep: list[int]
    steps: list[ContractionStep]

    def __init__(self, cols: list[Bits] | None = None, q: Quadratic | None = None):
        self.parity = []
        self.input_upper = []
        self.columns = []
        self.upper = []
        self.keep = []
        self.steps = []
        if cols is None or q is None:
            return
        n = len(cols)
        columns = [Bits(c) for c in cols]
        adj = [Bits(u) for u in q.upper]
        l = list(q.linear)
        self.input_upper = [Bits(u) for u in q.upper]
        self.parity = [v & 1 for v in l]
        hidden = Bits(0)
        active = Bits(0)
        for j in range(n):
            active.set(j)
        for j in range(n):
            if columns[j].empty():
                hidden.set(j)
            for h in q.upper[j].indices():
                adj[h].set(j)
        while not hidden.empty():
            degrees = [_adj_degree(adj, active, j) for j in range(n)]
            h = _pivot(hidden, degrees)
            active.clear(h)
            hidden.clear(h)
            v = adj[h] & active
            if l[h] & 1:
                self.steps.append(ContractionStep(h, n, True, Bits(0), Bits(v), Bits(0)))
                for j in v.indices():
                    l[j] ^= 1
                    _clifford_row_update(adj[j], v, Bits(0), j)
                continue
            if v.empty():
                self.steps.append(ContractionStep(h, n, False, Bits(0), Bits(0), Bits(0)))
                continue
            candidates = v & hidden
            if candidates.empty():
                candidates = v
            degrees = [_adj_degree(adj, active, j) for j in range(n)]
            p = _pivot(candidates, degrees)
            active.clear(p)
            if hidden.bit(p):
                hidden.clear(p)
            support = v & active
            neighbors = adj[p] & active
            cp = columns[p]
            self.steps.append(ContractionStep(h, p, False, Bits(support), Bits(neighbors), Bits(cp)))
            empty = Bits(0)
            for j in sorted((support | neighbors).indices()):
                sj = support.bit(j)
                nj = neighbors.bit(j)
                l[j] ^= (l[p] & 1) * sj
                _clifford_row_update(
                    adj[j], support if (nj ^ (sj and (l[p] & 1))) else empty, neighbors if sj else empty, j
                )
                if sj:
                    columns[j] ^= cp
        self.keep = active.indices()
        self.upper = _compact_clifford(adj, self.keep)
        self.columns = [columns[j] for j in self.keep]

    def matches(self, q: Quadratic) -> bool:
        if len(q.linear) != len(self.parity) or q.upper != self.input_upper:
            return False
        for j in range(len(self.parity)):
            if (q.linear[j] & 1) != self.parity[j]:
                return False
        return True

    def evaluate(self, width: int, base: Bits, l: list[int], power: int, phase: int) -> Ket:
        """magna ``CliffordContraction::evaluate`` (stabilizer.hpp:343-381)."""
        k = Ket()
        k.width = width
        k.base = Bits(base)
        k.power = power
        k.phase = phase
        l = list(l)
        n = len(l)
        for s in self.steps:
            lh = l[s.h]
            if s.odd:
                sign = -1 if lh == 1 else 1
                for j in s.neighbors.indices():
                    l[j] = mod4(l[j] + sign)
                k.power += 1
                k.phase += 1 if lh == 1 else -1
                continue
            k.power += 2
            rhs = lh // 2
            if s.p == n:
                if rhs:
                    k.zero = True
                    return k
                continue
            lp = l[s.p]
            k.phase += 2 * rhs * lp
            if rhs:
                k.base ^= s.column
            for j in sorted((s.support | s.neighbors).indices()):
                sj = s.support.bit(j)
                nj = s.neighbors.bit(j)
                l[j] = mod4(l[j] + lp * sj + 2 * sj * nj + 2 * rhs * (nj ^ ((lp & 1) * sj)))
        k.columns = [Bits(c) for c in self.columns]
        k.upper = [Bits(u) for u in self.upper]
        k.linear = [l[j] for j in self.keep]
        k.phase = mod8(k.phase)
        return k

    def support(self, width: int, base: Bits, l: list[int]) -> Ket:
        """magna ``CliffordContraction::support`` (stabilizer.hpp:315-342)."""
        k = Ket()
        k.width = width
        k.base = Bits(base)
        l = list(l)
        n = len(l)
        for s in self.steps:
            lh = l[s.h]
            if s.odd:
                sign = -1 if lh == 1 else 1
                for j in s.neighbors.indices():
                    l[j] = mod4(l[j] + sign)
                continue
            rhs = lh // 2
            if s.p == n:
                if rhs:
                    k.zero = True
                    return k
                continue
            lp = l[s.p]
            if rhs:
                k.base ^= s.column
            for j in sorted((s.support | s.neighbors).indices()):
                sj = s.support.bit(j)
                nj = s.neighbors.bit(j)
                l[j] = mod4(l[j] + lp * sj + 2 * sj * nj + 2 * rhs * (nj ^ ((lp & 1) * sj)))
        k.columns = [Bits(c) for c in self.columns]
        return k


def contract(k: Ket, track_global_phase: bool = True) -> Ket:
    """magna ``contract`` (stabilizer.hpp:404-419)."""
    change = column_change(k.columns)
    q = restrict_q(k.linear, k.upper, Bits(0), change, track_global_phase)
    old = k.columns
    k.columns = [xors(old, change[j]) for j in range(len(change))]
    k.linear = q.linear
    k.upper = q.upper
    if track_global_phase:
        k.phase += 2 * q.constant
    return contract_reduced(k, track_global_phase)
