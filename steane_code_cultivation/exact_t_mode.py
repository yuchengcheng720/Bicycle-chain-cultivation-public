# -*- coding: utf-8 -*-
"""Exact S->T mode rewrite.

stim has no T/T_DAG gates, so all parsing/coordinate/mask work happens on the S-version text; this
module produces the T-version text fed to clifft:

1. Seed replacement: over the whole text `\bS_DAG\b -> T_DAG` and `\bS\b -> T` (\b guarantees no
   accidental hits inside S_DAG or in gate names such as SQRT_Z).
2. Check-basis rewrite: every MPP group containing a Y participant becomes a sandwich
   `T_DAG <qubits>; MPP X<qubits>; T <qubits>` —
   "T_DAG first, then measure X" <-> measuring T·X·T† = (X+Y)/√2 (the deterministic-parity check
   channel); the trailing T removes the frame so that later X/Z groups sharing these qubits are not
   polluted by T conjugation
   (leaving the frame in place introduces a biased 0.25 column).
3. Group order preserved: groups within one MPP instruction are emitted in their original order (the
   relative order of the Y groups' sandwiched MPP and the X/Z groups' MPP is unchanged), so the
   measurement-record bit order matches the S version —
   DETECTOR rec[-k] offsets are fixed by the text, and only an unchanged bit order lets the detector
   semantics/mask computed on the S version correspond one-to-one with the T version.

The rewrite neither adds nor removes measurements: an original Y group is 1 measurement bit, and the
sandwich's MPP X is likewise 1 bit.
"""
import re

_MPP_LINE = re.compile(r"^(MPP(?:\([^()]*\))?)(\s+\S.*)$")
_TARGET = re.compile(r"^!?([XYZ])(\d+)$")   # prefix ! = inverted result (the Y variant's tail boundary reads −Y^⊗7)

_MEAS_GATES = ("M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ",
               "MPP", "MXX", "MYY", "MZZ", "MPAD")


def _split_mpp_groups(targets: str) -> list[list[str]]:
    """MPP target string -> list of per-group targets. 'Y0*Y3*Y7 X0*X3' -> [['Y0','Y3','Y7'], ['X0','X3']]."""
    groups = []
    for token in targets.split():
        parts = token.split("*")
        for p in parts:
            if not _TARGET.match(p):
                raise ValueError(f"cannot parse MPP target {p!r} (line fragment {targets!r})")
        groups.append(parts)
    return groups


def _group_qubits(group: list[str]) -> list[int]:
    return [int(_TARGET.match(t).group(2)) for t in group]


def _group_is_y(group: list[str]) -> bool:
    return any(_TARGET.match(t).group(1) == "Y" for t in group)


def _group_to_x(group: list[str]) -> str:
    if any(t.startswith("!") for t in group):
        raise NotImplementedError(f"T rewrite does not support inverted Y groups {group} (only --mode Y circuits have them; Y mode gets no T rewrite)")
    return "*".join("X" + str(q) for q in _group_qubits(group))


def tmode_report(s_text: str) -> dict:
    """Rewrite-relevant statistics of the S-version text (for test assertions and manifest records)."""
    n_mpp_groups = 0
    n_y_groups = 0
    y_group_qubits = []
    n_seed_gates = 0
    for line in s_text.splitlines():
        if line.startswith("MPP"):
            m = _MPP_LINE.match(line)
            if m is None:
                raise ValueError(f"cannot parse MPP line: {line!r}")
            for group in _split_mpp_groups(m.group(2)):
                n_mpp_groups += 1
                if _group_is_y(group):
                    n_y_groups += 1
                    y_group_qubits.append(_group_qubits(group))
        elif re.match(r"^(?:S|S_DAG)(?:\s|$)", line):
            n_seed_gates += len(line.split()) - 1
    return {
        "n_mpp_groups": n_mpp_groups,
        "n_y_groups": n_y_groups,
        "y_group_qubits": y_group_qubits,
        "n_seed_gates": n_seed_gates,
    }


def to_t_mode_text(s_text: str) -> str:
    """S-version circuit text -> clifft-compilable T-version text (with structure self-checks)."""
    if "REPEAT" in s_text:
        raise NotImplementedError(
            "d3 cultivation circuits have no REPEAT blocks; the line-by-line rewrite logic must be extended first"
        )

    # 1. seed replacement
    text = re.sub(r"\bS_DAG\b", "T_DAG", s_text)
    text = re.sub(r"\bS\b", "T", text)

    # 2. rewrite MPP lines containing Y participants, line by line
    n_y_rewritten = 0
    out_lines = []
    for line in text.splitlines():
        if not line.startswith("MPP"):
            out_lines.append(line)
            continue
        m = _MPP_LINE.match(line)
        if m is None:
            raise ValueError(f"cannot parse MPP line: {line!r}")
        gate, groups = m.group(1), _split_mpp_groups(m.group(2))
        pending_xz: list[list[str]] = []

        def flush_xz():
            if pending_xz:
                merged = " ".join("*".join(g) for g in pending_xz)
                out_lines.append(f"{gate} {merged}")
                pending_xz.clear()

        for group in groups:
            if _group_is_y(group):
                flush_xz()
                qubits = _group_qubits(group)
                out_lines.append("T_DAG " + " ".join(str(q) for q in qubits))
                out_lines.append(f"{gate} {_group_to_x(group)}")
                out_lines.append("T " + " ".join(str(q) for q in qubits))
                n_y_rewritten += 1
            else:
                pending_xz.append(group)
        flush_xz()

    if n_y_rewritten == 0:
        raise ValueError("no MPP group with a Y participant found — T mode requires at least one Y check channel")

    result = "\n".join(out_lines) + "\n"
    _assert_structure_preserved(s_text, result, n_y_rewritten)
    return result


def _assert_structure_preserved(s_text: str, t_text: str, n_y_rewritten: int) -> None:
    """Structure self-checks: detector/observable text unchanged; MPP group count and measurement bit
    count unchanged."""
    def extract(text, pred):
        return [ln for ln in text.splitlines() if pred(ln)]

    assert extract(s_text, lambda l: l.startswith("DETECTOR")) == \
           extract(t_text, lambda l: l.startswith("DETECTOR")), "DETECTOR lines were modified"
    assert extract(s_text, lambda l: l.startswith("OBSERVABLE_INCLUDE")) == \
           extract(t_text, lambda l: l.startswith("OBSERVABLE_INCLUDE")), "OBSERVABLE lines were modified"

    def mpp_group_count(text):
        return sum(len(_split_mpp_groups(_MPP_LINE.match(l).group(2)))
                   for l in text.splitlines() if l.startswith("MPP"))

    def meas_bit_count(text):
        """Total measurement bits: target count of M-type gates + MPP group count (1 bit per group)."""
        total = 0
        for l in text.splitlines():
            m = re.match(r"^([A-Z_]+)(?:\([^()]*\))?(?:\s+(.*))?$", l)
            if m is None:
                continue
            gate, rest = m.group(1), m.group(2) or ""
            if gate in _MEAS_GATES:
                total += len(rest.split()) if gate != "MPP" else 0
                if gate == "MPP":
                    total += len(_split_mpp_groups(rest))
                elif gate == "MPAD":
                    total += len(rest.split())
        return total

    assert mpp_group_count(s_text) == mpp_group_count(t_text), "MPP group count changed"
    assert meas_bit_count(s_text) == meas_bit_count(t_text), "total measurement bit count changed"
    assert n_y_rewritten == tmode_report(s_text)["n_y_groups"], "rewritten Y group count mismatch"
