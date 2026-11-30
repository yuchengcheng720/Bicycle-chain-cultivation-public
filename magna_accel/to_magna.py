"""stim / clifft circuit text -> magna circuit text (.magna).

The `convert` output is anchored byte-for-byte by tests/test_to_magna.py (the double-circuit fixture md5).

magna's syntax is close to stim: the instructions used by this repository's circuits -- CX/CZ (including the
classical feed-forward `CX rec[-k] q`), H, S/S_DAG, T/T_DAG, R/RX, M/MX/MPP,
X_ERROR/Z_ERROR/DEPOLARIZE1/DEPOLARIZE2, E(p), DETECTOR, OBSERVABLE_INCLUDE, QUBIT_COORDS, SHIFT_COORDS, TICK --
are passed through unchanged. This module does only three things:

  1. Pauli-product rotation rewrite (for input texts that contain TPP / SPP instructions; the repository's circuit
     generators write T/T_DAG directly and do not go through this step):
       TPP Z_a*Z_b*...    -> parity ancilla u (|0>): CX a u; CX b u; ...; T u; CX a u; ...
                             (u returns to |0>; this applies the phase omega on the Z...Z=-1 subspace, = TPP)
       TPP_DAG Z_a*...    -> same with T_DAG u
       SPP / SPP_DAG      -> same with S / S_DAG u (the S surrogate, used to check magna against stim on Clifford
                             circuits)
     Only all-Z Pauli products are supported (otherwise an assertion fails); u is the circuit's maximum qubit
     index + 1; the gadget is noiseless.
  2. Append `POSTSELECT det[i] ...` at the end (magna's DETECTOR is the raw parity; all of them must be verified
     to be 0 at p=0 before they can be postselected directly).
  3. Optionally drop the lines starting with `E(` (= keep only the p sector, the "base" circuit; E(p_init) is the
     injection noise).

REPEAT blocks are not handled (this repository's T-mode texts contain no REPEAT; encountering one raises). No
check is made that magna supports the remaining instructions -- magna.load_circuit will report those; FrameKeys
keeps its own instruction whitelist (magna_fast._SKIP and the propagation rules).

Upstream circuit texts:
  * steane_code_cultivation: exact_t_mode.to_t_mode_text(str(make_noisy_circuit(...))) (already contains T/T_DAG);
  * switching: build_route2(..., version="clifft").circuit (text, already contains T/T_DAG).
"""
from __future__ import annotations

_ROT = {"TPP": "T", "TPP_DAG": "T_DAG", "SPP": "S", "SPP_DAG": "S_DAG"}


def convert(text: str, post_dets: list[int]) -> str:
    """Original interface: rewrite the TPP/SPP lines and append POSTSELECT at the end when post_dets is non-empty."""
    qmax = max_qubit(text)
    u = qmax + 1
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("TPP ", "TPP_DAG ", "SPP ", "SPP_DAG ")):
            gate = _ROT[s.split()[0]]
            for prod in s.split()[1:]:             # one line may carry several Pauli products (stim merges same-name instructions)
                terms = prod.split("*")
                assert all(t.startswith("Z") for t in terms), s
                qs = [int(t[1:]) for t in terms]
                out += [f"CX {q} {u}" for q in qs] + [f"{gate} {u}"] + [f"CX {q} {u}" for q in qs]
        else:
            out.append(line)
    if post_dets:
        out.append("POSTSELECT " + " ".join(f"det[{i}]" for i in post_dets))
    return "\n".join(out) + "\n"


def max_qubit(text: str) -> int:
    """The maximum qubit index appearing in the circuit (skipping rec[...] and DETECTOR/OBSERVABLE/TICK/POSTSELECT lines)."""
    m = 0
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("DETECTOR", "OBSERVABLE", "TICK", "POSTSELECT")):
            continue
        body = s.split(None, 1)[1] if " " in s else ""
        for tok in body.split():
            if tok.startswith("rec["):
                continue
            for t in tok.split("*"):
                t = t.lstrip("!XYZ")
                if t.isdigit():
                    m = max(m, int(t))
    return m


def count_detectors(text: str) -> int:
    """Number of DETECTOR lines (= stim num_detectors, provided there is no REPEAT)."""
    return sum(1 for line in text.splitlines() if line.strip().startswith("DETECTOR"))


def to_magna(text: str, post="all", drop_e: bool = False) -> str:
    """Main entry: stim / clifft text -> .magna text.

    post: "all" (default, postselect on all detectors), a list of detector indices, or None/[] (no postselection).
    drop_e: drop the lines starting with `E(` (keep only the p sector).
    """
    if any(line.strip().startswith("REPEAT") for line in text.splitlines()):
        raise NotImplementedError("to_magna: REPEAT blocks are not handled; flatten first (stim Circuit.flattened())")
    if any(line.strip().startswith("POSTSELECT") for line in text.splitlines()) and post:
        raise ValueError("to_magna: the input already contains POSTSELECT and postselection was requested")
    lines = text.splitlines()
    if drop_e:
        lines = [x for x in lines if not x.startswith("E(")]
        text = "\n".join(lines) + "\n"
    if isinstance(post, str):
        if post != "all":
            raise ValueError(f"to_magna: post must be 'all', an index list, or None; got {post!r}")
        dets = list(range(count_detectors(text)))
    else:
        dets = list(post or [])
    return convert(text, dets)
