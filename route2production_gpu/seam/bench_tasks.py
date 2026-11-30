# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# The code from XScalar to derive_contribution reimplements, in Python, logic of magna
# (https://github.com/itpyi/magna, commit 5684747, MPL-2.0), from the files under
# core/magna/native/:
#   runtime/file_execution.hpp, runtime/file_statistics.hpp,
#   foundation/numeric.hpp, foundation/scalar.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""Production task construction and host-side exact rational derivation for bench.

Contents (the parts used by the ``bench_twopass_fullgpu`` production path):
- ``build_params``: the route 2 T-block formal-batch params (read from the CPU stack defaults;
  the assertion also cross-checks the ``config.driver`` constants against the CPU stack defaults
  (``switching/run/run_formal.py``) and stops on drift);
- ``build_twopass_tasks``: the cheap/formal task pair over two registries with one ``lower_record_success``;
- ``XScalar`` ... ``derive_contribution``: a bitwise replica of HistoryResult::contribution(),
  used as the derive cross-check of accepted shots (equal to the device value bitwise or at 1e-12 relative);
- ``empty_stream_arrays``: the stream arrays of a zero-accepted chunk (nonzero acceptance goes through
  bench's batch stream repack).
"""
from __future__ import annotations

import math

import numpy as np

from route2production_gpu.config import defaults as D


def build_params(seed: int) -> dict:
    """Default params of the route 2 formal batch, read from the CPU stack defaults (a drift in the default assertion stops the run)."""
    from soft_output_decoder import AUG_ITER_PENALTY_C          # noqa: PLC0415
    from run.route2_magna import RELAY_KWARGS_ROUTE2            # noqa: PLC0415
    from run.run_formal import CLI_DEFAULTS, resolve_relay_params, route_defaults   # noqa: PLC0415
    rd = route_defaults(D.CIRCUIT_ROUTE, D.CIRCUIT_STATE, D.CIRCUIT_NOISE)
    _, relay_kw, _ = resolve_relay_params("", None, route=D.CIRCUIT_ROUTE)
    assert rd["p_init"] == 3.356e-7 and rd["l"] == 5 and rd["rounds"] == 7 and rd["check"] == "catm3z"
    assert rd["min_layer"] == 3 and CLI_DEFAULTS["p"] == 1e-3 and CLI_DEFAULTS["row_cache_size"] == 200_000
    assert float(AUG_ITER_PENALTY_C) == 2.4 and relay_kw == dict(RELAY_KWARGS_ROUTE2)
    # The CPU stack defaults match the config.driver constants item by item (the constants are the A-layer record, the CPU stack is the source of truth)
    assert (rd["p_init"], rd["l"], rd["rounds"], rd["check"], rd["min_layer"]) == (
        D.CIRCUIT_P_INIT, D.CIRCUIT_L, D.CIRCUIT_ROUNDS, D.CIRCUIT_CHECK, D.CIRCUIT_MIN_LAYER)
    assert CLI_DEFAULTS["p"] == D.CIRCUIT_P and CLI_DEFAULTS["row_cache_size"] == D.ROW_CACHE_SIZE
    assert float(AUG_ITER_PENALTY_C) == D.AUG_ITER_PENALTY_C_EXPECT
    return {"route": 2, "state": "T", "l": rd["l"], "rounds": rd["rounds"], "p": CLI_DEFAULTS["p"],
            "p_init": rd["p_init"], "noise": "uniform", "min_layer": rd["min_layer"], "check": rd["check"],
            "seed": int(seed), "relay_backend": D.RELAY_BACKEND, "relay_seed": int(seed),
            "row_cache_size": int(CLI_DEFAULTS["row_cache_size"]),
            "aug_iter_penalty_c": float(AUG_ITER_PENALTY_C), "relay_kwargs": relay_kw}


def build_twopass_tasks(b, stub_cb, lookup_cb):
    """(comp_cheap, comp_formal): the cheap/formal task pair
    (two registries, one lower_record_success; the cheap task has no observables/ideal_state)."""
    import magna                                                # noqa: PLC0415
    from magna import _native                                   # noqa: PLC0415
    from magna.circuit_file import _circuit_from_native, _circuit_handle   # noqa: PLC0415
    from run.route2_magna import CTRL_NAME, MAGNA_OPTIONS       # noqa: PLC0415

    nring, num_sampled = b.nring, b.num_sampled
    reg1, reg2 = magna.ControllerRegistry(), magna.ControllerRegistry()
    reg1.register(CTRL_NAME, stub_cb, version="twopass-p1-stub-zero")
    reg2.register(CTRL_NAME, lookup_cb, version="twopass-p2-lookup")
    circ1 = magna.parse_circuit(b.magna_text, controllers=reg1)
    circ2 = magna.parse_circuit(b.magna_text, controllers=reg2)
    phys, outputs, target = _native.lower_record_success(_circuit_handle(circ1), tuple(range(nring)))
    if len(outputs) != nring or len(set(outputs)) != nring:
        raise ValueError(f"magna record-success lowering produced {len(outputs)} output bits (expected 2l = {nring})")
    pc1 = _circuit_from_native(phys, circ1.controllers)
    pc2 = _circuit_from_native(phys, circ2.controllers)
    tc2 = _circuit_from_native(target, circ2.controllers)
    if pc1.num_records < num_sampled:
        raise ValueError(f"record count after lowering {pc1.num_records} < sampled records {num_sampled}")
    task_cheap = {"schema_version": 1, "outputs": list(outputs), "sample_records": list(range(num_sampled))}
    task_formal = {"schema_version": 1, "outputs": list(outputs), "observables": [[0, 1 << r] for r in range(nring)],
                   "sample_records": list(range(num_sampled))}
    comp_cheap = magna.compile_circuit(pc1, task=task_cheap, options=dict(MAGNA_OPTIONS))
    comp_formal = magna.compile_circuit(pc2, task=task_formal, options=dict(MAGNA_OPTIONS), ideal_state=tc2)
    return comp_cheap, comp_formal


def empty_stream_arrays(num_sampled: int) -> tuple[dict, int]:
    """The pass-3 stream arrays and R of a zero-accepted chunk.

    With an empty accepted set there is nothing to repack: the 2-D rounds table is (0, 0) and the per-shot table
    keeps 1 placeholder row.
    """
    arr = {
        "k_noise": np.zeros(0, np.int32),
        "noise_selected_flat": np.zeros(0, np.int64),
        "noise_selected_off": np.zeros(1, np.int64),
        "round_kind": np.full((0, 0), -1, np.int8),
        "round_drawn": np.zeros((0, 0), np.uint8),
        "round_word_bits": np.zeros((0, 0), np.int32),
        "round_word_len": np.zeros((0, 0), np.int32),
        "round_word_bytes": np.zeros(0, np.uint8),
        "round_obs_len": np.zeros((0, 0), np.int32),
        "round_obs_bytes": np.zeros(0, np.int8),
        "sector_bytes": np.zeros((1, 1), np.uint8),
        "controller_bits": np.full((1, 1), -1, np.int8),
        "samples": np.zeros((1, int(num_sampled)), np.int8),
        "contradictions": np.zeros(1, np.int64),
        "proposal_denominator_hex": np.zeros(1, dtype="U64"),
        "weight_n_hex": np.zeros(1, dtype="U40"),
        "weight_d_hex": np.zeros(1, dtype="U40"),
        "weight_sci_mantissa": np.zeros(1, np.float64),
        "weight_sci_exponent": np.zeros(1, np.int64),
    }
    return arr, 0


# =====================================================================================
# Host-side exact float derivation: a bitwise replica of HistoryResult::contribution()
# (runtime/file_execution.hpp:34-48, runtime/file_statistics.hpp:32-64,
#  foundation/numeric.hpp scaled_real_ratio/integer_ratio/exact_ratio,
#  foundation/scalar.hpp real_sign/normalize).
# Measured (route2 p=1e-3, 158 accepted shots over 4 seeds): acceptance always takes the "== mass => weight ready"
#  shortcut, error always 0 (zero shortcut), moments always 1 (== mass shortcut) - the production values are all zero/one
#  under the same conventions; the integer_ratio/exact_ratio branches are implemented but never hit at this parameter point.
# =====================================================================================
_INT_MAX = 2 ** 31 - 1


class XScalar:
    """Exact scalar over Z[omega, 1/2] (mirrors foundation/scalar.hpp:normalize/plus-minus/times/real_sign)."""
    __slots__ = ("c", "power")

    def __init__(self, c=(0, 0, 0, 0), power=0):
        self.c = tuple(int(v) for v in c)
        self.power = int(power)

    def normalize(self):
        shift = None
        for v in self.c:
            if v:
                tz = (abs(v) & -abs(v)).bit_length() - 1
                shift = tz if shift is None else min(shift, tz)
        if shift is None:
            return XScalar()
        if shift:
            return XScalar(tuple(v >> shift for v in self.c), self.power + shift)
        return self

    def is_zero(self):
        return not any(self.c)

    def __add__(self, o):
        p = min(self.power, o.power)
        return XScalar(tuple((self.c[j] << (self.power - p)) + (o.c[j] << (o.power - p))
                             for j in range(4)), p).normalize()

    def __neg__(self):
        return XScalar(tuple(-v for v in self.c), self.power)

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        c = [0, 0, 0, 0]
        for i in range(4):
            for j in range(4):
                t = self.c[i] * o.c[j]
                if i + j >= 4:
                    t = -t
                c[(i + j) % 4] += t
        return XScalar(tuple(c), self.power + o.power).normalize()

    def real_sign(self):
        a, b = self.c[0], self.c[1]
        if self.c[2] != 0 or self.c[1] != -self.c[3]:
            raise ValueError("probability is not exactly real")
        if a == 0:
            return 0 if b == 0 else (-1 if b < 0 else 1)
        if b == 0:
            return -1 if a < 0 else 1
        if (a < 0) == (b < 0):
            return -1 if a < 0 else 1
        lhs, rhs = a * a, 2 * b * b
        if lhs == rhs:
            return 0
        return (-1 if a < 0 else 1) if lhs > rhs else (-1 if b < 0 else 1)


def _from_int(v: int) -> XScalar:
    return XScalar((int(v), 0, 0, 0), 0).normalize()


def _integer_ratio(n: int, d: int):
    """numeric_detail::integer_ratio (seed approximation + exact correction loop == exact floor + round-half-even)."""
    nb, db = n.bit_length(), d.bit_length()
    exponent = nb - db
    ge = (n >= (d << exponent)) if exponent >= 0 else ((n << -exponent) >= d)
    if ge:
        exponent += 1
    shift = 53 - exponent
    if shift >= 0:
        q, r = divmod(n << shift, d)
    else:
        q, r = divmod(n, d << -shift)
    if 2 * r > d or (2 * r == d and (q & 1)):
        q += 1
    if q == 1 << 53:
        q >>= 1
        exponent += 1
    return (math.ldexp(float(q), -53), exponent)


def _exact_ratio(num: XScalar, den: XScalar):
    """numeric_detail::exact_ratio: exponent bisection + 53-bit mantissa bisection of (a+b*sqrt2)/(c+d*sqrt2), all exact integers."""
    nb = max((num.c[0] and abs(num.c[0]).bit_length()) or 0, (num.c[1] and abs(num.c[1]).bit_length()) or 0)
    db = max((den.c[0] and abs(den.c[0]).bit_length()) or 0, (den.c[1] and abs(den.c[1]).bit_length()) or 0)
    difference = num.power - den.power
    bound = nb + db + 6
    lower, upper = difference - bound, difference + bound

    def compare_power(exp):
        return (num + XScalar(den.c, den.power + exp) * XScalar((-1, 0, 0, 0), 0)).real_sign()

    while upper - lower > 1:
        middle = (lower + upper) // 2
        if compare_power(middle) >= 0:
            lower = middle
        else:
            upper = middle
    exponent = lower + 1
    scaled = XScalar(num.c, num.power + 53 - exponent)
    lo, hi = 1 << 52, 1 << 53
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if (scaled + den * XScalar((-middle, 0, 0, 0), 0)).real_sign() >= 0:
            lo = middle
        else:
            hi = middle
    half = (scaled * XScalar((2, 0, 0, 0), 0)
            + den * XScalar((-(2 * lo + 1), 0, 0, 0), 0)).real_sign()
    if half > 0 or (half == 0 and (lo & 1)):
        lo += 1
    if lo == 1 << 53:
        lo >>= 1
        exponent += 1
    return (math.ldexp(float(lo), -53), exponent)


def scaled_real_ratio(num: XScalar, den: XScalar):
    """foundation/numeric.hpp::scaled_real_ratio routed per case (same-coefficient shortcut / <=53-bit IEEE division /
    integer_ratio / exact_ratio)."""
    sign = num.real_sign()
    if den.real_sign() <= 0:
        raise ValueError("scalar ratio denominator must be positive")
    if sign == 0:
        return (0.0, 0)
    if sign < 0:
        num = num * XScalar((-1, 0, 0, 0), 0)
    difference = num.power - den.power
    if num.c == den.c:
        return (sign * 0.5, difference + 1)
    if num.c[1] == 0 and den.c[1] == 0 and abs(num.c[0]).bit_length() <= 53 and abs(den.c[0]).bit_length() <= 53:
        ratio = float(num.c[0]) / float(den.c[0])
        mantissa, exponent = math.frexp(ratio)
        return (sign * mantissa, difference + exponent)
    if num.c[1] == 0 and den.c[1] == 0:
        m, e = _integer_ratio(num.c[0], den.c[0])
        return (sign * m, e + difference)
    m, e = _exact_ratio(num, den)
    return (sign * m, e)


def _ranged(pair):
    """file_statistics.hpp::ranged_value."""
    if pair is None:
        return None
    m, e = pair
    if not math.isfinite(m):
        raise ValueError("finite scientific mantissa required")
    if e > _INT_MAX:
        return math.inf if m > 0 else -math.inf
    if e < -_INT_MAX:
        return 0.0
    number = math.ldexp(m, int(e))
    if not math.isfinite(number):
        return None
    if m != 0 and number == 0:
        return None
    return number


def derive_contribution(acc, err, moments, history, tnorm, weight_n, weight_d, prepared, proposal_den):
    """HistoryResult::contribution() replica: 13 exact scalars + noise weight + proposal denominator ->
    the acceptance/error/moments floats and weight_scientific."""
    one = XScalar((1, 0, 0, 0), 0)
    numerators = [acc * tnorm, err] + [m * tnorm for m in moments]
    inverse = _from_int(proposal_den) if proposal_den is not None else None
    if inverse is not None:
        numerators = [v * inverse if v is not None else None for v in numerators]
    mass = (one if proposal_den is not None else history) * tnorm
    n_s, d_s = _from_int(weight_n), _from_int(weight_d)
    weight = prepared if prepared is not None else scaled_real_ratio(n_s, d_s)
    values = []
    for v in numerators:
        if v is None:
            values.append(None)
        elif v.is_zero():
            values.append(_ranged((0.0, 0)))
        elif v.c == mass.c and v.power == mass.power:
            values.append(_ranged(weight))
        else:
            values.append(_ranged(scaled_real_ratio(v * n_s, mass * d_s)))
    weight_final = (scaled_real_ratio(history * inverse * n_s, d_s) if inverse is not None else weight)
    return {"acceptance": values[0], "error": values[1], "moments": values[2:], "weight_scientific": weight_final}
