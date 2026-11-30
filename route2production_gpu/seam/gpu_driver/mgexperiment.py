# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Python transcription of magna (https://github.com/itpyi/magna, commit 5684747,
# MPL-2.0), from the file under core/magna/native/:
#   runtime/file_execution.hpp
# The magna licence text is THIRD_PARTY_LICENSES/LICENSE.magna.
"""The 13-query per-shot replay — CPU reference semantics.

Transcribes ``CompiledExperiment::CausalSample`` and ``evaluate``
(runtime/file_execution.hpp:547-781 of magna upstream 5684747) against the
static tables of the exported schedule (``schedule.npz``, see ``schedule_io``)
and the per-shot S1 snapshot captured by the patched magna core:

    noise indices -> faults -> F0 = feedback_constant ^ noise frame
    decisions     -> protocol frames -> F1 = F0 ^ sum(decision frames)
    sector        = sector_support.base ^ columns·coordinates
    round 1 (controller callback, frame epoch F0): request/observe/append
    round 2 (sample_records,     frame epoch F1): request/observe/append
    Q1  history    = session.mass_committed(F1)
    Q2  acceptance = completed_total(engine, "acceptance", F1, session)
    Q3+ moments    = total(engine, events=known rows, rhs=known values, x, z, F1)
    Q13 error      = completed_total(target, "fidelity", continuation(F1), session)
                     with the Scalar synthesis of evaluate_fidelity
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .mgbits import Bits, xors
from .mgscalar import Scalar, omega
from .mgstate import (
    CausalKnowledge,
    FrameContinuation,
    PlanTransport,
    ReferenceHistoryBoundary,
    ReferenceNetworkTable,
    ReferenceRecordMap,
    SamplingNetworkPlan,
    SamplingNetworkSession,
    completed_total,
)
from .mgnetwork import (
    BoundarySpec,
    CompiledNetwork,
    Frame,
    ReferenceTransform,
    boundary_sum,
)
from .mgcontraction import Ket


@dataclass
class NoiseAction:
    anchor: str
    gates: list[tuple[int, int]]  # (pauli code, wire)
    report: str = ""


@dataclass
class ControllerInput:
    records: Bits  # mask over record indices
    constant: int
    decisions: list[int]  # decision_order indices


@dataclass
class Callback:
    ident: str
    inputs: list[ControllerInput]
    outputs: list[int]  # decision_order indices, callback-output order


@dataclass
class Snapshot:
    """S1 snapshot of one shot (the per-shot capture of the patched magna core)."""

    selected_actions: list[int]  # global action indices, ascending
    protocol_decisions: list[int]  # per decision_order position (callback output order)
    sector_coordinates: Bits
    words: list[Bits]  # per round: the sampled word (pending order)
    # verification redundancies
    weight_n: int = 1
    weight_d: int = 1
    proposal_exponent: int = 0
    controller_returned: list[int] | None = None


@dataclass
class Schedule:
    """Static tables of the exported schedule, engine + target stages."""

    physical: int = 0
    magic_slots: int = 0
    nrecords: int = 0
    plan_magic: list[int] = field(default_factory=list)
    transport: PlanTransport = field(default_factory=PlanTransport)
    noise_actions: list[NoiseAction] = field(default_factory=list)
    decision_order: list[int] = field(default_factory=list)
    callbacks: list[Callback] = field(default_factory=list)
    sample_records: list[int] = field(default_factory=list)
    sector_support: Ket = field(default_factory=Ket)
    # records: record index -> physical row ("m{j}" -> row)
    record_rows: list[int] = field(default_factory=list)
    # query networks
    moment_networks: list[CompiledNetwork] = field(default_factory=list)
    moment_events: list[Bits] = field(default_factory=list)  # static known rows ++ selection rows
    moment_selection_outcomes: list[int] = field(default_factory=list)  # static rhs tail (task.outcomes)
    observables: list[tuple[Bits, Bits]] = field(default_factory=list)  # (x, z)
    acceptance: ReferenceNetworkTable | None = None
    fidelity: ReferenceNetworkTable | None = None
    caps_rows: dict[str, list[Bits]] = field(default_factory=dict)
    sampling: ReferenceNetworkTable | None = None
    sampling_plan: SamplingNetworkPlan | None = None
    sampling_records: ReferenceRecordMap | None = None
    target_continuation: FrameContinuation | None = None
    target_normalization: Scalar = field(default_factory=lambda: Scalar((1, 0, 0, 0), 0))
    traced_count: int = 0
    fidelity_common: bool = False
    report_anchors: dict[str, tuple[str, int]] = field(default_factory=dict)  # report -> (anchor, wire)


@dataclass
class ShotState:
    """Derived per-shot state shared by the reference and the engine."""

    frame: Frame = field(default_factory=Frame)
    sector: Bits = field(default_factory=Bits)
    known: CausalKnowledge = field(default_factory=CausalKnowledge)
    committed: ReferenceHistoryBoundary | None = None
    session: SamplingNetworkSession | None = None
    observed: list[list[int]] = field(default_factory=list)  # per-round observe outputs
    contradictions: int = 0


def noise_faults(schedule: Schedule, snapshot: Snapshot) -> tuple[list[tuple[int, int, int]], list[str]]:
    """First derivation step: selected action indices -> packed faults + flips.

    Mirrors ``noise_actions`` (file_plans.hpp:104-117) + ``pack`` (84-96):
    report actions append flips; gate actions append (location, wire, pauli).
    Fault list order follows the action index order (magna iterates the
    selected list; the map ordering only affects same-anchor grouping, which
    ``fault_frame``'s stable sort by location index renders irrelevant except
    for equal-location ordering — the ascending index order matches).
    """
    faults: list[tuple[int, int, int]] = []
    flips: list[str] = []
    for index in snapshot.selected_actions:
        action = schedule.noise_actions[index]
        if action.report:
            flips.append(action.report)
        else:
            location = schedule.transport.locations[action.anchor].index
            for pauli, wire in action.gates:
                faults.append((location, wire, pauli))
    return faults, flips


def flip_faults(schedule: Schedule, flips: list[str]) -> list[tuple[int, int, int]]:
    """``pack``: report flips become X faults at the report's (anchor, wire)."""
    faults = []
    for report in flips:
        anchor, wire = schedule.report_anchors[report]
        faults.append((schedule.transport.locations[anchor].index, wire, 1))
    return faults


def derive_state(schedule: Schedule, snapshot: Snapshot) -> ShotState:
    """Full per-shot derivation: S1 snapshot -> frames, sector, echelon, session.

    Callback order follows ``CausalSample::controllers``: each callback's
    inputs() runs at the current frame epoch, then its outputs apply the
    protocol frames (file_execution.hpp:711-746).
    """
    faults, flips = noise_faults(schedule, snapshot)
    faults = faults + flip_faults(schedule, flips)
    frame = schedule.transport.feedback_constant.copy()
    noise_frame = schedule.transport.fault_frame(faults)
    frame.x ^= noise_frame.x
    frame.z ^= noise_frame.z
    values = [0] * len(schedule.decision_order)
    state = ShotState(frame=frame)
    coordinates = snapshot.sector_coordinates
    sector = schedule.sector_support.base ^ xors(schedule.sector_support.columns, coordinates)
    state.sector = sector
    session = SamplingNetworkSession(schedule.sampling_plan, schedule.plan_magic, sector)
    state.session = session
    state.committed = session.committed
    known = state.known
    word_index = 0
    decision_index = 0
    # ---- round 1: controller callbacks — inputs at the current frame, then
    # the returned decision bits apply protocol frames (epoch advances).
    for callback in schedule.callbacks:
        expressions = []
        for inp in callback.inputs:
            bit = inp.constant
            for d in inp.decisions:
                bit ^= values[d]
            expressions.append((inp.records, bit))
        observed = _inputs(schedule, state, known, session, expressions, snapshot.words[word_index], frame)
        state.observed.append(observed)
        word_index += 1
        for k in range(len(callback.outputs)):
            position = callback.outputs[k]
            bit = snapshot.protocol_decisions[decision_index + k]
            values[position] = bit
            if bit:
                f = schedule.transport.protocol_frames[position]
                frame.x ^= f.x
                frame.z ^= f.z
        decision_index += len(callback.outputs)
    # ---- round 2: sample_records at the final frame epoch F1
    expressions = [(_unit(r), 0) for r in schedule.sample_records]
    observed = _inputs(schedule, state, known, session, expressions, snapshot.words[word_index], frame)
    state.observed.append(observed)
    # ---- evaluate() preamble: synchronize + update_common with the final frame
    session.committed.synchronize(frame)
    session.update_common(frame, schedule.physical)
    state.contradictions = session.committed.contradictions
    return state


def _unit(r: int) -> Bits:
    from .mgbits import unit

    return unit(r)


def _inputs(
    schedule: Schedule,
    state: ShotState,
    known: CausalKnowledge,
    session: SamplingNetworkSession,
    expressions: list[tuple[Bits, int]],
    word: Bits,
    frame: Frame,
) -> list[int]:
    """``CausalSample::inputs`` (file_execution.hpp:613-678) — replay branch: the
    word is supplied by the snapshot; the echelon and committed appends are
    recomputed exactly.

    Timing note: the native sampler updates the session (elimination geometry
    included) inside ``support_committed``/``query_committed`` on every *non-
    affine* round — the affine fast path does not.  The replay must reproduce
    those intermediate updates, otherwise ``matches`` fires at a different
    quadratic and the contraction structure diverges."""
    request = known.request(expressions)
    rows = schedule.sampling_records(request.pending)
    session.committed.synchronize(frame)
    affine = (
        schedule.sampling_records.affine_values(
            request.pending, rows, len(session.committed.parent.closed), frame, state.sector
        )
        if request.pending
        else Bits(0)
    )
    if request.pending and affine is None:
        session.update(frame, schedule.physical)
    before = len(known.rows)
    observed = known.observe(request, word)
    next_index = before
    for j in range(len(request.pending)):
        if next_index >= len(known.rows):
            break
        if request.pending[j] == known.rows[next_index]:
            physical = None
            if rows[j].size() <= len(session.committed.parent.closed):
                physical = Bits(0)
                for bit in request.pending[j].indices():
                    physical.set(schedule.sampling_records.physical[bit])
            session.committed.append(rows[j], known.values[next_index], physical)
            next_index += 1
    return observed


def record_row(schedule: Schedule, mask: Bits) -> Bits:
    """``record_names`` + ``engine.rows``: a record-space mask -> the physical
    row (XOR of the records' physical rows)."""
    row = Bits(0)
    for index in mask.indices():
        row ^= _unit_physical(schedule.record_rows[index])
    return row


def _unit_physical(row: int) -> Bits:
    b = Bits(0)
    b.set(row)
    return b


def moment_events_static(schedule: Schedule) -> list[Bits]:
    """The static known-row set (physical rows) used by the moment networks —
    ``plan_file_queries`` (causal.hpp:106-128): the echelon insertion structure
    is value-independent, so an all-zero word replay yields the row set/order."""
    known = CausalKnowledge()
    for callback in schedule.callbacks:
        expressions = [(inp.records, 0) for inp in callback.inputs]
        request = known.request(expressions)
        known.observe(request, Bits(0))
    expressions = [(_unit(r), 0) for r in schedule.sample_records]
    request = known.request(expressions)
    known.observe(request, Bits(0))
    return [record_row(schedule, mask) for mask in known.rows]


def replay_shot(schedule: Schedule, snapshot: Snapshot) -> dict[str, object]:
    """Full 13-query replay of one shot — the CPU single-lane reference."""
    state = derive_state(schedule, snapshot)
    frame = state.frame
    session = state.session
    out: dict[str, object] = {}
    # Q1 history
    out["history"] = session.mass_committed(frame) if session is not None else Scalar((1, 0, 0, 0), 0)
    # Q2 acceptance
    out["acceptance"] = completed_total(
        schedule.acceptance.reference,
        schedule.acceptance,
        frame,
        schedule.plan_magic,
        schedule.caps_rows["acceptance"],
        state.committed,
        session.common if session is not None else None,
        True,
    )
    # Q3.. moments: rhs = known values ++ the static task outcomes tail
    rhs = list(state.known.values) + list(schedule.moment_selection_outcomes)
    moments = []
    for r, (x, z) in enumerate(schedule.observables):
        network = schedule.moment_networks[r]
        result = network.evaluate(frame, schedule.plan_magic, rhs, False, False, None)
        moments.append(boundary_sum(result.terms, [], []))
    out["moments"] = moments
    # Q13 error
    target_frame = schedule.target_continuation.apply(frame) if schedule.target_continuation else frame
    target_success = completed_total(
        schedule.fidelity.reference,
        schedule.fidelity,
        target_frame,
        schedule.plan_magic,
        schedule.caps_rows["fidelity"],
        state.committed,
        session.common if session is not None else None,
        schedule.fidelity_common,
    )
    target_success = target_success * Scalar((1, 0, 0, 0), schedule.traced_count)
    out["target_success"] = target_success
    out["error"] = out["acceptance"] * schedule.target_normalization + target_success * Scalar((-1, 0, 0, 0), 0)
    out["contradictions"] = state.contradictions
    return out
