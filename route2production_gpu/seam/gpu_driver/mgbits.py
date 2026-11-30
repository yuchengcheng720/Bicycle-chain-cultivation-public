# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the file under core/magna/native/:
#   foundation/bits.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Packed GF(2) vectors (Bits) and factorizations — CPU reference semantics.

Faithful transcription of magna upstream ``foundation/bits.hpp`` (5684747):
uint64 words, LSB-first, trailing zero words trimmed.  ``BitsLess`` is the
numeric order of the little-endian packed integer (fewer words = smaller;
then highest differing word decides), which is the ordering magna's
``std::map<Bits, ...>`` imposes on phase counters — term ORDER is part of the
bitwise contract between the exported schedule tables and the engines.
"""
from __future__ import annotations

import numpy as np

WORDS = np.uint64  # dtype of packed words


def _trim(w: np.ndarray) -> np.ndarray:
    """Drop trailing zero words (magna ``Bits::trim``)."""
    n = w.size
    while n and w[n - 1] == 0:
        n -= 1
    return w[:n]


class Bits:
    """Little-endian packed bit vector.  ``len(obj.w)`` words; ``size()`` = highest set bit + 1."""

    __slots__ = ("w",)

    def __init__(self, value: int | np.ndarray | "Bits" = 0):
        if isinstance(value, Bits):
            self.w = value.w.copy()
            return
        if isinstance(value, np.ndarray):
            self.w = _trim(value.astype(np.uint64).copy())
            return
        v = int(value)
        if v < 0:
            raise ValueError("Bits from negative integer")
        if v == 0:
            self.w = np.zeros(0, dtype=np.uint64)
        else:
            words = []
            while v:
                words.append(v & 0xFFFFFFFFFFFFFFFF)
                v >>= 64
            self.w = np.array(words, dtype=np.uint64)

    # -- basic predicates ---------------------------------------------------
    def empty(self) -> bool:
        return self.w.size == 0

    def bit(self, j: int) -> int:
        wj = j >> 6
        return int(j // 64 < self.w.size and ((self.w[wj] >> (j & 63)) & 1))

    def size(self) -> int:
        """magna ``Bits::size``: 64*(words-1) + (64 - clz(top word))."""
        if self.w.size == 0:
            return 0
        top = int(self.w[-1])
        return 64 * (self.w.size - 1) + (top.bit_length())

    def count(self) -> int:
        return sum(int(v).bit_count() for v in self.w) if self.w.size else 0

    def parity(self) -> int:
        return self.count() & 1

    def indices(self) -> list[int]:
        out = []
        for i, v in enumerate(self.w):
            v = int(v)
            while v:
                out.append(i * 64 + (v & -v).bit_length() - 1)
                v &= v - 1
        return out

    def each(self):
        return self.indices()

    # -- mutation -----------------------------------------------------------
    def flip(self, j: int) -> None:
        wj = j >> 6
        if wj >= self.w.size:
            self.w = np.concatenate([self.w, np.zeros(wj + 1 - self.w.size, dtype=np.uint64)])
        self.w[wj] ^= np.uint64(1) << np.uint64(j & 63)
        self.w = _trim(self.w)

    def set(self, j: int) -> None:
        if not self.bit(j):
            self.flip(j)

    def clear(self, j: int) -> None:
        if self.bit(j):
            self.flip(j)

    # -- operators ----------------------------------------------------------
    def __xor__(self, other: "Bits") -> "Bits":
        n = max(self.w.size, other.w.size)
        r = np.zeros(n, dtype=np.uint64)
        r[: self.w.size] ^= self.w
        r[: other.w.size] ^= other.w
        return Bits(r)

    def __ixor__(self, other: "Bits") -> "Bits":
        n = max(self.w.size, other.w.size)
        if self.w.size < n:
            self.w = np.concatenate([self.w, np.zeros(n - self.w.size, dtype=np.uint64)])
        self.w[: other.w.size] ^= other.w
        self.w = _trim(self.w)
        return self

    def __and__(self, other: "Bits") -> "Bits":
        n = min(self.w.size, other.w.size)
        return Bits(self.w[:n] & other.w[:n])

    def __or__(self, other: "Bits") -> "Bits":
        n = max(self.w.size, other.w.size)
        r = np.zeros(n, dtype=np.uint64)
        r[: self.w.size] |= self.w
        r[: other.w.size] |= other.w
        return Bits(r)

    def __eq__(self, other) -> bool:
        return isinstance(other, Bits) and self.w.size == other.w.size and bool((self.w == other.w).all())

    def __hash__(self):
        return hash(self.w.tobytes())

    def __lt__(self, other: "Bits") -> bool:
        """magna ``BitsLess``: numeric order of the packed integer."""
        if self.w.size != other.w.size:
            return self.w.size < other.w.size
        for i in range(self.w.size - 1, -1, -1):
            if self.w[i] != other.w[i]:
                return int(self.w[i]) < int(other.w[i])
        return False

    def __repr__(self):
        return f"Bits({int(self)})"

    def __int__(self):
        v = 0
        for i in range(self.w.size - 1, -1, -1):
            v = (v << 64) | int(self.w[i])
        return v

    # -- derived pieces -----------------------------------------------------
    def parity_and(self, other: "Bits") -> int:
        n = min(self.w.size, other.w.size)
        acc = 0
        for i in range(n):
            acc ^= (int(self.w[i]) & int(other.w[i])).bit_count()
        return acc & 1

    def above(self, j: int) -> "Bits":
        """Bits strictly above position j (magna ``Bits::above``)."""
        r = self.w.copy()
        wj = j >> 6
        r[: min(r.size, wj)] = 0
        if wj < r.size:
            r[wj] &= np.uint64(0) if (j & 63) == 63 else (~np.uint64(0) << np.uint64((j & 63) + 1))
        return Bits(r)

    def low(self, n: int) -> "Bits":
        words = n // 64 + bool(n % 64)
        a = self.w[: min(self.w.size, words)].copy()
        if n % 64 and a.size == words:
            a[-1] &= np.uint64((1 << (n % 64)) - 1)
        return Bits(a)

    def rshift(self, n: int) -> "Bits":
        words, shift = n // 64, n % 64
        if words >= self.w.size:
            return Bits(0)
        r = np.zeros(self.w.size - words, dtype=np.uint64)
        for j in range(r.size):
            r[j] = self.w[j + words] >> np.uint64(shift)
            if shift and j + words + 1 < self.w.size:
                r[j] |= self.w[j + words + 1] << np.uint64(64 - shift)
        return Bits(r)

    __rshift__ = rshift

    def lshift(self, n: int) -> "Bits":
        if self.w.size == 0:
            return Bits(0)
        words, shift = n // 64, n % 64
        r = np.zeros(words + self.w.size + bool(shift), dtype=np.uint64)
        for j in range(self.w.size):
            r[j + words] |= self.w[j] << np.uint64(shift)
            if shift:
                r[j + words + 1] |= self.w[j] >> np.uint64(64 - shift)
        return Bits(r)

    __lshift__ = lshift

    def xor_above(self, b: "Bits", j: int) -> None:
        """In-place: XOR the part of ``b`` strictly above j (magna ``xor_above``)."""
        first = j >> 6
        if first >= b.w.size:
            return
        n = max(self.w.size, b.w.size)
        if self.w.size < n:
            self.w = np.concatenate([self.w, np.zeros(n - self.w.size, dtype=np.uint64)])
        if (j & 63) != 63:
            self.w[first] ^= b.w[first] & (
                np.uint64(0) if False else (~np.uint64(0) << np.uint64((j & 63) + 1))
            )
        for k in range(first + 1, b.w.size):
            self.w[k] ^= b.w[k]
        self.w = _trim(self.w)

    def materialize(self) -> "Bits":
        return self

    def to01(self, width: int | None = None) -> str:
        n = self.size() if width is None else width
        return "".join(str(self.bit(j)) for j in range(n))

    def to_uint64_row(self, words: int) -> np.ndarray:
        """Padded little-endian uint64 row of exactly ``words`` words."""
        r = np.zeros(words, dtype=np.uint64)
        r[: min(words, self.w.size)] = self.w[: min(words, self.w.size)]
        return r


def unit(j: int) -> Bits:
    b = Bits(0)
    b.set(j)
    return b


def ones(n: int) -> Bits:
    if n == 0:
        return Bits(0)
    w = np.full((n + 63) // 64, ~np.uint64(0), dtype=np.uint64)
    return Bits(w).low(n)


def xors(rows: list[Bits], mask: Bits) -> Bits:
    """XOR of ``rows[j]`` for j in mask (magna ``xors``)."""
    r = np.zeros(0, dtype=np.uint64)
    for j in mask.indices():
        row = rows[j].w
        if r.size < row.size:
            r = np.concatenate([r, np.zeros(row.size - r.size, dtype=np.uint64)])
        r[: row.size] ^= row
    return Bits(r)


def xor_rows_prefix(out: Bits, rows: list[Bits], mask: Bits, limit: int) -> Bits:
    """magna ``xor_rows_prefix``: apply only the input prefix [0, limit) to out."""
    limit = min(limit, len(rows))
    r = out
    for j in mask.indices():
        if j >= limit:
            break
        row = rows[j].w
        if r.w.size < row.size:
            r.w = np.concatenate([r.w, np.zeros(row.size - r.w.size, dtype=np.uint64)])
        r.w[: row.size] ^= row
    r.w = _trim(r.w)
    return r


def parities(rows: list[Bits], value: Bits) -> Bits:
    """Pack dot products rows[j]·value (magna ``parities``)."""
    if value.empty():
        return Bits(0)
    n = (len(rows) + 63) // 64
    w = np.zeros(n, dtype=np.uint64)
    for first in range(0, len(rows), 64):
        word = 0
        for j in range(first, min(first + 64, len(rows))):
            word |= rows[j].parity_and(value) << (j - first)
        w[first // 64] = word
    return Bits(w)


def transpose(cols: list[Bits], width: int) -> list[Bits]:
    """magna ``transpose``: columns -> rows (row i has bit j iff col j has bit i)."""
    rows = [Bits(0) for _ in range(width)]
    for j, col in enumerate(cols):
        if col.size() > width:
            raise ValueError("column outside width")
        for i in col.indices():
            rows[i].set(j)
    return rows


class Factor:
    """magna ``Factor``: ordered pivots + full row provenance (stabilizer.hpp:53-91)."""

    def __init__(self, rows: list[Bits] | None = None, n: int = 0):
        self.pivots: dict[int, tuple[Bits, Bits]] = {}
        self.zeros: list[Bits] = []
        self.kernel: list[Bits] = []
        if rows is None:
            return
        index: dict[int, tuple[Bits, Bits]] = {}
        for i, row in enumerate(rows):
            r = Bits(row)
            t = unit(i)
            while not r.empty():
                j = r.size() - 1
                if j >= n or j not in index:
                    break
                r ^= index[j][0]
                t ^= index[j][1]
            if r.empty():
                self.zeros.append(t)
            else:
                j = r.size() - 1
                # index resize in magna is implicit (dict here)
                self.pivots[j] = (r, t)
                index[j] = (r, t)
        for j in range(n):
            if j not in index:
                self.kernel.append(self.solve(Bits(0), unit(j)))

    def consistent(self, rhs: Bits) -> bool:
        for t in self.zeros:
            if t.parity_and(rhs):
                return False
        return True

    def solve(self, rhs: Bits, v: Bits | None = None) -> Bits:
        if v is None:
            v = Bits(0)
        for j in sorted(self.pivots):
            r, t = self.pivots[j]
            if r.parity_and(v) ^ t.parity_and(rhs):
                v.flip(j)
        return v


def solve_matrix(factor: Factor, n_events: int) -> tuple[list[Bits], list[Bits]]:
    """Synthesize the linear solve operator: columns S[:, a] = solve(unit(a)).

    Returns (shift_columns, zeros_rows) — shift = XOR of columns where rhs bit
    set; consistency = parity(zeros_row & rhs) == 0 for all rows.  This is the
    precomputed fixed operator the GPU engine consumes (prototype method).
    """
    cols = [factor.solve(unit(a)) for a in range(n_events)]
    return cols, list(factor.zeros)
