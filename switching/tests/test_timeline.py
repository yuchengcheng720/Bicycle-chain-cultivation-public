# -*- coding: utf-8 -*-
"""Scheduler: same-step conflicts, live qubits and the idle rule, noise emission order, p=0 emits no noise,
measurement numbering and rec offsets."""
import pytest
import stim

from core.timeline import NotLive, StepConflict, Timeline


def _noise_lines(tl, kind):
    return [x for x in tl.lines if x.startswith(kind + "(")]


def test_same_qubit_twice_in_step_raises():
    tl = Timeline(1e-3)
    s = tl.step()
    s.reset("Z", [0, 1])
    with pytest.raises(StepConflict):
        s.reset("X", [1])
    tl2 = Timeline(1e-3)
    tl2.run_step(lambda s: s.reset("Z", [0, 1, 2]))
    s = tl2.step()
    s.cx([(0, 1)])
    with pytest.raises(StepConflict):
        s.cx([(2, 0)])
    with pytest.raises(StepConflict):
        s.measure("Z", [1])
    with pytest.raises(RuntimeError):     # cannot open a new step before the previous one is committed
        tl2.step()


def test_unprepared_qubit_raises_and_quiet_exempt():
    tl = Timeline(1e-3, quiet=[9])
    tl.run_step(lambda s: s.reset("Z", [0]))
    with pytest.raises(NotLive):
        tl.run_step(lambda s: s.cx([(0, 1)]))
    tl2 = Timeline(1e-3, quiet=[9])
    tl2.run_step(lambda s: s.reset("Z", [0]))
    tl2.run_step(lambda s: s.cx([(9, 0)]))            # a noiseless reference qubit can take part directly
    assert _noise_lines(tl2, "DEPOLARIZE2") == []     # pairs containing a noiseless qubit get no DEP2


def test_live_set_and_idle_rule():
    p = 0.01
    tl = Timeline(p, quiet=[9])
    tl.free("H 9", [9])
    tl.run_step(lambda s: s.reset("Z", [0, 1, 2]))                    # no idle counted before entering: no DEP1
    tl.run_step(lambda s: s.cx([(0, 1)]))                             # 2 idle
    tl.run_step(lambda s: s.measure("Z", [0]))                        # 1, 2 idle; 0 leaves
    tl.run_step()                                                     # empty step: 1, 2 idle
    tl.enter([5])                                                     # encoded-input entry
    tl.run_step(lambda s: s.reset("X", [0]))                          # 0 re-enters (touched this step); 1, 2, 5 idle
    tl.run_step(lambda s: s.gate1("T", [5]))                          # DEP1(5) after the gate; 0, 1, 2 idle
    dep1 = _noise_lines(tl, "DEPOLARIZE1")
    assert dep1 == [f"DEPOLARIZE1({p}) 2", f"DEPOLARIZE1({p}) 1 2", f"DEPOLARIZE1({p}) 1 2",
                    f"DEPOLARIZE1({p}) 1 2 5", f"DEPOLARIZE1({p}) 5", f"DEPOLARIZE1({p}) 0 1 2"]
    assert tl.live == {0, 1, 2, 5} and tl.num_steps == 6
    assert all("9" not in x.split()[1:] for x in dep1)                # noiseless qubits never go idle
    assert tl.lines.count("TICK") == 6


def test_noise_order_within_step():
    p = 0.002
    tl = Timeline(p)
    tl.run_step(lambda s: (s.reset("X", [0]), s.reset("Z", [1])))
    tl.run_step(lambda s: s.cx([(0, 1)]))
    tl.run_step(lambda s: (s.measure("X", [0]), s.measure("Z", [1])))
    assert tl.lines == [
        "RX 0", "R 1", f"Z_ERROR({p}) 0", f"X_ERROR({p}) 1", "TICK",
        "CX 0 1", f"DEPOLARIZE2({p}) 0 1", "TICK",
        f"Z_ERROR({p}) 0", f"X_ERROR({p}) 1", "MX 0", "M 1", "TICK"]


def test_p0_emits_no_noise():
    tl = Timeline(0.0)
    tl.run_step(lambda s: s.reset("Z", [0, 1]))
    tl.run_step(lambda s: s.cx([(0, 1)]))
    tl.run_step(lambda s: s.gate1("H", [0]))
    tl.run_step(lambda s: s.measure("Z", [0, 1]))
    assert not any("(" in x for x in tl.lines)


def test_measurement_records_and_detectors():
    tl = Timeline(0.0)
    tl.run_step(lambda s: s.reset("Z", [0, 1, 2]))
    tl.run_step(lambda s: s.cx([(0, 1)]))
    out = {}
    tl.run_step(lambda s: out.update(a=s.measure("Z", [0, 1]), b=s.measure("Z", [2])))
    assert out == {"a": [0, 1], "b": [2]}
    tl.run_step(lambda s: s.reset("X", [0]))
    rec = tl.mpp(["X0"])
    tl.detector([out["a"][0], out["a"][1]], 1, "Z", 0)
    tl.detector([rec[0]], 2, "X", 0)
    tl.observable([out["b"][0]], "q2 Zbar")
    tl.emit_observables()
    assert tl.lines[-3:] == ["DETECTOR(1, 1, 0) rec[-4] rec[-3]", "DETECTOR(2, 0, 0) rec[-1]",
                             "OBSERVABLE_INCLUDE(0) rec[-2]"]
    c = stim.Circuit(tl.text())
    d, o = c.compile_detector_sampler(seed=1).sample(200, separate_observables=True)
    assert d.sum() == 0 and o.sum() == 0
    assert tl.detector_layer.tolist() == [1, 2] and tl.detector_basis.tolist() == [1, 0]


def test_free_ops_do_not_count_and_open_step_guard():
    tl = Timeline(0.01)
    tl.free("R 0 1", [0, 1])                 # noiseless reset: enters, but adds no noise
    tl.free("M 1", [1], nmeas=1)             # noiseless destructive measurement: leaves
    assert tl.live == {0} and tl.num_measurements == 1 and not any("(" in x for x in tl.lines)
    s = tl.step()
    with pytest.raises(RuntimeError):
        tl.free("TICK")
    tl.commit(s)
    assert tl.lines[-2:] == ["DEPOLARIZE1(0.01) 0", "TICK"]
