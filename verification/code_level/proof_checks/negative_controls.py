#!/usr/bin/env python3
"""Negative controls for proof_checks.py: perturb one definition at a time and require the
matching check to FAIL, so a PASS in proof_checks.py is not vacuous."""
import importlib
import io
import contextlib
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))


def run(mutate, func, *args):
    import proof_checks as pc
    pc = importlib.reload(pc)
    mutate(pc)
    pc.FAIL.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        func(pc)(*args)
    return sorted(set(pc.FAIL))


cases = [
    ("wrong Steane stabilizer {0,1,2,4}", lambda pc: setattr(pc, "STEANE", [0, 1, 2, 4]), lambda pc: pc.check_C1, (8,), "C1"),
    ("wrong Omega_1", lambda pc: pc.OMEGA.__setitem__(1, [1, 3, 4, 7, 9, 11]), lambda pc: pc.check_C2_C3, (6,), "C2"),
    ("wrong Bell pairing on half 0", lambda pc: pc.BELL.__setitem__(0, [(7, 9), (8, 12), (10, 11)]), lambda pc: pc.check_C2_C3, (6,), "C2"),
    ("wrong psi entry", lambda pc: pc.PSI[1].__setitem__(2, {10, 11}), lambda pc: pc.check_C2_C3, (10,), "C3"),
    ("wrong embedding shift C_1 = 5", lambda pc: pc.CSHIFT.__setitem__(1, 5), lambda pc: pc.check_C2_C3, (6,), "C2"),
    ("wrong footprint entry", lambda pc: pc.FOOT[(0, 1)].__setitem__(2, {2, 4}), lambda pc: pc.check_C2_C3, (6,), "C2"),
    ("wrong polynomial a = 1+y^3+xy^2+xy^5", lambda pc: setattr(pc, "A_TERMS", [(0, 0), (0, 3), (1, 2), (1, 5)]), lambda pc: pc.check_A, (4,), "A3"),
]
bad = 0
for name, mut, f, args, want in cases:
    got = run(mut, f, *args)
    ok = want in got
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  negative control: {name} -> failed checks {got} (expected {want})")
print("ALL NEGATIVE CONTROLS DETECTED" if not bad else f"{bad} NEGATIVE CONTROLS NOT DETECTED")
sys.exit(1 if bad else 0)
