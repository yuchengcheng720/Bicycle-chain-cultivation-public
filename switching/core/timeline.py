"""Time-step scheduler: physical operations are registered step by step; on commit, noise and idling are added
automatically per the "noise and scheduling conventions" (README).

One step (Step) = the span between two TICKs. The caller registers operations within a step; `commit` emits
the stim instructions in this order:
  1. pre-measurement noise: X_ERROR(p) before M, Z_ERROR(p) before MX;
  2. the operations themselves (in registration order, one line per registration);
  3. post-gate noise: X_ERROR(p) after R, Z_ERROR(p) after RX, DEPOLARIZE2(p) after CX, DEPOLARIZE1(p) after
     one-qubit gates (Clifford or T etc.);
  4. idling: physical qubits alive at the start of the step, untouched by any operation of the step, and not
     in the noiseless set get DEPOLARIZE1(p) (data and ancillas alike, in ascending qubit number);
  5. TICK.
Registering the same qubit twice within one step → StepConflict. With p = 0 no noise instructions are emitted.

Live-qubit set live:
  * entering: in-step R/RX (effective after commit); R/RX in noiseless segments; `enter(qs)` (declared by the
    caller after the input blocks' ideal encoding).
  * leaving: in-step destructive M/MX (effective after commit); M/MX in noiseless segments; `leave(qs)`.
    After leaving, an R/RX is required to re-enter.
  * CX / one-qubit gate / M / MX on a not-live qubit within a step → NotLive (guards against missed resets);
    qubits of the noiseless set are exempt.
Noiseless set quiet (e.g. the reference qubits R_d of the stim version): never noised, never counted idle,
may be operated at any time.
Noiseless segments (`free`): input encoding, E(p_init), terminal MPP, TPP/TPP_DAG and other boundary
instructions — emitted verbatim, with no noise, no idle accounting and no step.

Measurement records: `Step.measure` / `free_measure` / `mpp` return absolute measurement numbers (counted
from 0 and assigned in emission order; within a step in registration order, so the number is already fixed at
registration time). `detector` / `observable` register by absolute number; at emission they become
rec[absolute number − current total]. Detector coordinates DETECTOR(layer, basis, index), basis 0 = X,
1 = Z.

The stim and clifft versions share the same step sequence; clifft differs only at the boundaries (TPP/TPP_DAG
inside `free`, no reference qubits). The scheduler imposes no restriction on instruction names (`Step.op` can
register any instruction together with its post-gate noise).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BASIS_INDEX = {"X": 0, "Z": 1}

# post-reset noise / pre-measurement noise
_POST = {"R": "X_ERROR", "RX": "Z_ERROR"}
_PRE = {"M": "X_ERROR", "MX": "Z_ERROR"}
_RESETS = ("R", "RX")
_MEASURES = ("M", "MX")


class StepConflict(ValueError):
    """The same qubit was registered twice within one step."""


class NotLive(ValueError):
    """An operation touched a qubit that is not prepared (or was already destructively measured)."""


@dataclass
class _Op:
    name: str
    targets: list            # targets written into the instruction line (int qubit numbers, or Pauli-product strings)
    qubits: list[int]        # physical qubits touched
    post: str | None         # post-gate noise name
    pre: str | None          # pre-measurement noise name
    gate1: bool = False      # marks a one-qubit gate (kept as a structural marker of the op kind)


class Step:
    """Operation registrar for one step; created by Timeline.step(), invalidated on commit."""

    def __init__(self, tl: "Timeline"):
        self._tl = tl
        self._ops: list[_Op] = []
        self._touched: set[int] = set()
        self._done = False

    # -- internal -----------------------------------------------------------------------------------
    def _claim(self, qs, need_live: bool):
        if self._done:
            raise RuntimeError("step already committed")
        for q in qs:
            if q in self._touched:
                raise StepConflict(f"qubit {q} operated twice within one step")
            if need_live and q not in self._tl.live and q not in self._tl.quiet:
                raise NotLive(f"qubit {q} not prepared (not in the live set)")
            self._touched.add(q)

    # -- registration -------------------------------------------------------------------------------
    def reset(self, basis: str, qs) -> None:
        """basis "Z" → R (X_ERROR after), "X" → RX (Z_ERROR after); after commit the qubits enter the live set."""
        name = {"Z": "R", "X": "RX"}[basis]
        qs = list(map(int, qs))
        self._claim(qs, need_live=False)
        self._ops.append(_Op(name, qs, qs, _POST[name], None))

    def cx(self, pairs) -> None:
        """One CX line (targets expanded as (control, target) pairs), DEPOLARIZE2(p) after."""
        flat = [int(q) for pr in pairs for q in pr]
        self._claim(flat, need_live=True)
        self._ops.append(_Op("CX", flat, flat, "DEPOLARIZE2", None))

    def gate1(self, name: str, qs) -> None:
        """One-qubit gate (H, S, T, T_DAG etc.), DEPOLARIZE1(p) after. Not used by route 1."""
        qs = list(map(int, qs))
        self._claim(qs, need_live=True)
        self._ops.append(_Op(name, qs, qs, "DEPOLARIZE1", None, gate1=True))

    def measure(self, basis: str, qs) -> list[int]:
        """basis "Z" → M (X_ERROR before), "X" → MX (Z_ERROR before); destructive, after commit the qubits
        leave. Returns absolute measurement numbers."""
        name = {"Z": "M", "X": "MX"}[basis]
        qs = list(map(int, qs))
        self._claim(qs, need_live=True)
        self._ops.append(_Op(name, qs, qs, None, _PRE[name]))
        return self._tl._alloc(len(qs))

    def op(self, name: str, targets, qubits, post: str | None = None, pre: str | None = None,
           nmeas: int = 0) -> list[int]:
        """Any instruction (e.g. an in-step TPP Z0*Z1 or multi-qubit Pauli gate). qubits = qubits touched
        (conflict and liveness checks); post/pre = post-gate / pre-measurement noise names (applied to all
        qubits); nmeas = number of measurement records produced."""
        qs = list(map(int, qubits))
        self._claim(qs, need_live=True)
        self._ops.append(_Op(name, list(targets), qs, post, pre))
        return self._tl._alloc(nmeas) if nmeas else []

    @property
    def touched(self) -> frozenset:
        return frozenset(self._touched)


class Timeline:
    """Builds the circuit text and detector metadata step by step. p = the uniform depolarizing strength;
    quiet = noiseless qubits (reference qubits etc.)."""

    def __init__(self, p: float, quiet=(), coords: bool = True, noise: str = "uniform"):
        if noise != "uniform":
            raise ValueError("noise must be 'uniform'")
        self.noise = noise
        self.p = float(p)
        self.quiet: set[int] = set(map(int, quiet))
        self.live: set[int] = set()
        self.lines: list[str] = []
        self.coords = coords
        self.num_measurements = 0
        self.num_steps = 0
        self.det_layer: list[int] = []
        self.det_basis: list[int] = []
        self.obs_recs: list[list[int]] = []
        self.obs_desc: list[str] = []
        self.max_qubit = -1
        self._open: Step | None = None

    # -- measurement numbers ------------------------------------------------------------------------
    def _alloc(self, k: int) -> list[int]:
        s = self.num_measurements
        self.num_measurements += k
        return list(range(s, s + k))

    def _see(self, qs):
        if qs:
            self.max_qubit = max(self.max_qubit, max(qs))

    def _noise(self, kind: str, qs, probability: float | None = None):
        probability = self.p if probability is None else probability
        if self.p > 0 and qs:
            self.lines.append(f"{kind}({probability}) " + " ".join(map(str, qs)))

    # -- steps --------------------------------------------------------------------------------------
    def step(self) -> Step:
        if self._open is not None:
            raise RuntimeError("the previous step has not been committed")
        self._open = Step(self)
        return self._open

    def commit(self, s: Step) -> None:
        """Emit this step's instructions in the module-documented order and update the live set."""
        if s is not self._open:
            raise RuntimeError("only the currently open step can be committed")
        quiet = self.quiet
        for o in s._ops:                                           # 1. pre-measurement noise
            if o.pre:
                self._noise(o.pre, [q for q in o.qubits if q not in quiet])
        for o in s._ops:                                           # 2. operations
            self.lines.append(f"{o.name} " + " ".join(map(str, o.targets)))
            self._see(o.qubits)
        for o in s._ops:                                           # 3. post-gate noise
            if o.post:
                if o.post == "DEPOLARIZE2":
                    prs = [o.qubits[i:i + 2] for i in range(0, len(o.qubits), 2)]
                    self._noise("DEPOLARIZE2", [q for pr in prs if not (set(pr) & quiet) for q in pr])
                else:
                    probability = self.p
                    self._noise(o.post, [q for q in o.qubits if q not in quiet], probability)
        idle = sorted(self.live - s._touched - quiet)              # 4. idling
        if self.noise == "uniform":
            self._noise("DEPOLARIZE1", idle)
        self.lines.append("TICK")                                  # 5. TICK
        for o in s._ops:                                           # live-set update
            if o.name in _RESETS:
                self.live.update(q for q in o.qubits if q not in quiet)
            elif o.name in _MEASURES:
                self.live.difference_update(o.qubits)
        s._done = True
        self._open = None
        self.num_steps += 1

    def run_step(self, *fills) -> Step:
        """Convenience: open a step, call each fill(step) (parallel slots) in turn, commit. Returns the
        committed step (its `touched` can be read)."""
        s = self.step()
        for f in fills:
            if f is not None:
                f(s)
        self.commit(s)
        return s

    # -- noiseless segments -------------------------------------------------------------------------
    def _no_open(self):
        if self._open is not None:
            raise RuntimeError("noiseless-segment instructions cannot be inserted in the middle of an open step")

    def free(self, line: str, qubits=(), nmeas: int = 0) -> list[int]:
        """Emit one noiseless instruction verbatim (encoding H/CX, E(p), TPP, MPP etc.). R/RX makes qubits
        enter, M/MX makes them leave (given via qubits)."""
        self._no_open()
        self.lines.append(line)
        qs = list(map(int, qubits))
        self._see(qs)
        name = line.split(None, 1)[0].split("(", 1)[0]
        if name in _RESETS:
            self.live.update(q for q in qs if q not in self.quiet)
        elif name in _MEASURES:
            self.live.difference_update(qs)
        return self._alloc(nmeas) if nmeas else []

    def mpp(self, products: list[str], qubits=()) -> list[int]:
        """Noiseless MPP (one line), returns absolute measurement numbers."""
        return self.free("MPP " + " ".join(products), qubits, nmeas=len(products))

    def tick(self) -> None:
        self._no_open()
        self.lines.append("TICK")

    def enter(self, qs) -> None:
        """Declare qubits as prepared (called after the input blocks' ideal encoding)."""
        self.live.update(int(q) for q in qs if int(q) not in self.quiet)

    def leave(self, qs) -> None:
        self.live.difference_update(int(q) for q in qs)

    # -- annotations --------------------------------------------------------------------------------
    def detector(self, recs, layer: int, basis: str, index: int) -> None:
        self._no_open()
        self.det_layer.append(int(layer))
        self.det_basis.append(BASIS_INDEX[basis])
        now = self.num_measurements
        head = f"DETECTOR({layer}, {BASIS_INDEX[basis]}, {index})" if self.coords else "DETECTOR"
        self.lines.append(head + " " + " ".join(f"rec[{r - now}]" for r in recs))

    def observable(self, recs, desc: str) -> int:
        """Register an observable (staged; `emit_observables` emits them all, numbered in registration
        order)."""
        self.obs_recs.append(list(recs))
        self.obs_desc.append(desc)
        return len(self.obs_recs) - 1

    def emit_observables(self) -> None:
        self._no_open()
        now = self.num_measurements
        for i, o in enumerate(self.obs_recs):
            self.lines.append(f"OBSERVABLE_INCLUDE({i}) " + " ".join(f"rec[{r - now}]" for r in o))

    # -- output -------------------------------------------------------------------------------------
    def text(self) -> str:
        if self._open is not None:
            raise RuntimeError("there is an uncommitted step")
        return "\n".join(self.lines) + "\n"

    @property
    def detector_layer(self) -> np.ndarray:
        return np.array(self.det_layer, int)

    @property
    def detector_basis(self) -> np.ndarray:
        return np.array(self.det_basis, int)


@dataclass
class SwitchCircuit:
    """Field-compatible circuit container (consumed directly by the downstream SoftOutputDecoder /
    acceptance_curve)."""
    circuit: object                    # version="stim": stim.Circuit; version="clifft": str (clifft circuit text)
    version: str
    postselect_mask: np.ndarray        # bool[num_detectors]: detector_layer <= postselect_layers
    detector_layer: np.ndarray         # int[num_detectors]: 1..rounds+1
    detector_basis: np.ndarray         # int[num_detectors]: 0 = X check, 1 = Z check
    observables: list[str]             # physical meaning of each observable (sector_matrices.observable_basis parses the Xbar/Zbar inside)
    num_detectors: int
    num_observables: int
    num_qubits: int
    num_measurements: int
    params: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return str(self.circuit) if self.version == "stim" else self.circuit
