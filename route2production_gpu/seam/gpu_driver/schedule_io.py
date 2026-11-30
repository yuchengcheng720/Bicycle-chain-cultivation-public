# -*- coding: utf-8 -*-
"""npz interface contract between the bc.selmany2 export side and the GPU engine.

``schedule.npz`` — the static export: one-time, cross-shot constant
(production copy: ``assets/relay_out/schedule.npz``).  Per-shot S1 snapshots
arrive in-process as stream dicts (``snapshots_from_data``; in-memory passthrough).

The module has no capture.npz synthesis/validation (load_capture/save_capture/CaptureSchemaError/
scalar_arrays); production does not use them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# schedule npz: the rebuilt engine Schedule serialized for the torch env
# --------------------------------------------------------------------------------------
SCHEDULE_FORMAT = "bc.selmany2.schedule-npz/1"
# one u64-row width covers every bit row of the schedule (engine physical
# 3092 + 160 magic slots = 3252 <= 52 * 64)
ROW_WORDS = 52
NET_TAGS = ("acceptance", "sampling", "fidelity") + tuple(f"moment{r}" for r in range(10))


def _pack_rows(rows, words: int = ROW_WORDS) -> np.ndarray:
    out = np.zeros((len(rows), words), dtype=np.uint64)
    for j, row in enumerate(rows):
        w = row.w if hasattr(row, "w") else np.asarray(row, dtype=np.uint64)
        if len(w):
            out[j, : len(w)] = w
    return out


def _pack_bits(value, words: int = ROW_WORDS) -> np.ndarray:
    row = value.w if hasattr(value, "w") else np.asarray(value, dtype=np.uint64)
    out = np.zeros(words, dtype=np.uint64)
    if len(row):
        out[: len(row)] = row
    return out


def _rows_words(m: int) -> int:
    return (m + 63) // 64


def _pack_upper(upper, n: int) -> np.ndarray:
    words = _rows_words(n)
    return _pack_rows(upper, words)


def save_schedule(path: Path, schedule, provenance: str = "route2-catm3z-l5-r7") -> None:
    """Serialize the rebuilt real Schedule (networks as their traced kernels +
    BoundarySpec inputs; transport and network tables) for the torch environment."""
    arrays: dict = {
        "format": np.array(SCHEDULE_FORMAT),
        "provenance": np.array(provenance),
        "physical": np.int64(schedule.physical),
        "magic_slots": np.int64(schedule.magic_slots),
        "nrecords": np.int64(schedule.nrecords),
        "plan_magic": np.array(schedule.plan_magic, dtype=np.int32),
    }
    nets = {
        "acceptance": (schedule.acceptance.reference, True),
        "sampling": (schedule.sampling.reference, True),
        "fidelity": (schedule.fidelity.reference, True),
    }
    for r, net in enumerate(schedule.moment_networks):
        nets[f"moment{r}"] = (net, False)

    def put_net(tag: str, net, stable: bool) -> None:
        p = f"net_{tag}"
        arrays[p + "_stable"] = np.uint8(stable)
        spec = net.boundary
        arrays[p + "_keep"] = _pack_rows(spec.keep)
        arrays[p + "_events"] = _pack_rows(spec.events)
        arrays[p + "_x"] = _pack_bits(spec.x)
        arrays[p + "_z"] = _pack_bits(spec.z)
        t = net.traced
        arrays[p + "_n"] = np.int64(t.clifford.n)
        arrays[p + "_zero"] = np.uint8(t.clifford.zero)
        arrays[p + "_linear"] = np.array(t.clifford.linear, dtype=np.int32)
        arrays[p + "_upper"] = _pack_upper(t.clifford.upper, t.clifford.n)
        arrays[p + "_constant"] = np.int32(t.clifford.constant)
        arrays[p + "_power"] = np.int64(t.clifford.power)
        arrays[p + "_boundary"] = _pack_rows([a for a, _ in t.clifford.boundary])
        arrays[p + "_boundary_bits"] = np.array([b for _, b in t.clifford.boundary], dtype=np.int32)
        arrays[p + "_terms"] = _pack_rows([a for a, _ in t.clifford.terms])
        arrays[p + "_terms_c"] = np.array([c for _, c in t.clifford.terms], dtype=np.int32)
        arrays[p + "_output_count"] = np.int64(t.clifford.output_count)
        arrays[p + "_bra"] = _pack_rows([a for a, _ in t.bra])
        arrays[p + "_bra_bits"] = np.array([b for _, b in t.bra], dtype=np.int32)
        arrays[p + "_ket"] = _pack_rows([a for a, _ in t.ket])
        arrays[p + "_ket_bits"] = np.array([b for _, b in t.ket], dtype=np.int32)
        arrays[p + "_physical"] = np.int64(net.physical)

    for tag, (net, stable) in nets.items():
        put_net(tag, net, stable)
    magic = schedule.acceptance.reference.magic
    arrays["net_magic_rows"] = _pack_rows([a for a, _ in magic])
    arrays["net_magic_bits"] = np.array([b for _, b in magic], dtype=np.int32)
    arrays["net_exponents"] = np.array(
        schedule.acceptance.reference.reference_exponents, dtype=np.int32
    )

    # ---- fault transport ----------------------------------------------------------
    transport = schedule.transport
    names = sorted(transport.locations)
    arrays["loc_names"] = np.array(names)
    arrays["loc_index"] = np.array([transport.locations[n].index for n in names], dtype=np.int32)
    arrays["loc_position"] = np.array([transport.locations[n].position for n in names], dtype=np.int32)
    hw = sorted(transport.histories)
    arrays["hist_wires"] = np.array(hw, dtype=np.int32)
    arrays["hist_off"] = np.array(
        [0] + [len(transport.histories[w]) for w in hw], dtype=np.int64
    ).cumsum()
    arrays["hist_op"] = np.array(
        [op for w in hw for op, _ in transport.histories[w]], dtype=np.int32
    )
    arrays["hist_succ"] = np.array(
        [succ for w in hw for _, succ in transport.histories[w]], dtype=np.int32
    )
    sw = sorted(transport.suffix)
    arrays["suf_wires"] = np.array(sw, dtype=np.int32)
    arrays["suf_off"] = np.array(
        [0] + [len(transport.suffix[w]) for w in sw], dtype=np.int64
    ).cumsum()
    arrays["suf_pos"] = np.array(
        [e.position for w in sw for e in transport.suffix[w]], dtype=np.int32
    )
    # each suffix node carries two complete transport frames (StoredFrame
    # x/z per Pauli) — four bit rows per node
    arrays["suf_xx"] = _pack_rows([e.x.x for w in sw for e in transport.suffix[w]])
    arrays["suf_xz"] = _pack_rows([e.x.z for w in sw for e in transport.suffix[w]])
    arrays["suf_zx"] = _pack_rows([e.z.x for w in sw for e in transport.suffix[w]])
    arrays["suf_zz"] = _pack_rows([e.z.z for w in sw for e in transport.suffix[w]])
    arrays["fb_x"] = _pack_bits(transport.feedback_constant.x)
    arrays["fb_z"] = _pack_bits(transport.feedback_constant.z)
    arrays["fb_p"] = np.int32(transport.feedback_constant.p)
    arrays["pf_x"] = _pack_rows([f.x for f in transport.protocol_frames])
    arrays["pf_z"] = _pack_rows([f.z for f in transport.protocol_frames])
    arrays["rf_x"] = _pack_rows([f.x for f in transport.recovery_frames])
    arrays["rf_z"] = _pack_rows([f.z for f in transport.recovery_frames])
    arrays["rec_rows"] = np.array(schedule.record_rows, dtype=np.int32)
    rep_names = sorted(schedule.report_anchors)
    arrays["rep_names"] = np.array(rep_names)
    arrays["rep_anchor"] = np.array(
        [schedule.report_anchors[n][0] for n in rep_names]
    )
    arrays["rep_wire"] = np.array(
        [schedule.report_anchors[n][1] for n in rep_names], dtype=np.int32
    )

    # ---- noise actions ------------------------------------------------------------
    counts = [len(a.gates) for a in schedule.noise_actions]
    arrays["na_off"] = np.array([0] + counts, dtype=np.int64).cumsum()
    arrays["na_anchor"] = np.array([a.anchor for a in schedule.noise_actions])
    arrays["na_report"] = np.array([a.report for a in schedule.noise_actions])
    arrays["na_pauli"] = np.array(
        [p for a in schedule.noise_actions for p, _ in a.gates], dtype=np.int8
    )
    arrays["na_wire"] = np.array(
        [w for a in schedule.noise_actions for _, w in a.gates], dtype=np.int32
    )

    # ---- controller callbacks and decisions -----------------------------------------
    arrays["decisions"] = np.int64(len(schedule.decision_order))
    ncb = len(schedule.callbacks)
    arrays["cb_count"] = np.int64(ncb)
    arrays["cbi_off"] = np.array(
        [0] + [len(c.inputs) for c in schedule.callbacks], dtype=np.int64
    ).cumsum()
    rec_words = _rows_words(max(schedule.nrecords, 1))
    arrays["cbi_records"] = _pack_rows(
        [inp.records for c in schedule.callbacks for inp in c.inputs], rec_words
    )
    arrays["cbi_constant"] = np.array(
        [inp.constant for c in schedule.callbacks for inp in c.inputs], dtype=np.int32
    )
    arrays["cbi_dec_off"] = np.array(
        [0] + [len(inp.decisions) for c in schedule.callbacks for inp in c.inputs], dtype=np.int64
    ).cumsum()
    arrays["cbi_dec"] = np.array(
        [d for c in schedule.callbacks for inp in c.inputs for d in inp.decisions], dtype=np.int32
    )
    arrays["cb_out_off"] = np.array(
        [0] + [len(c.outputs) for c in schedule.callbacks], dtype=np.int64
    ).cumsum()
    arrays["cb_out"] = np.array(
        [o for c in schedule.callbacks for o in c.outputs], dtype=np.int32
    )
    arrays["sample_records"] = np.array(schedule.sample_records, dtype=np.int32)

    # ---- sector support --------------------------------------------------------------
    sector = schedule.sector_support
    sec_words = _rows_words(max(sector.width, 1))
    arrays["sec_width"] = np.int64(sector.width)
    arrays["sec_base"] = _pack_bits(sector.base, sec_words)
    arrays["sec_cols"] = _pack_rows(sector.columns, sec_words)
    arrays["sec_linear"] = np.array(sector.linear, dtype=np.int32)
    arrays["sec_upper"] = _pack_upper(sector.upper, len(sector.columns))
    arrays["sec_power"] = np.int64(sector.power)
    arrays["sec_phase"] = np.int32(sector.phase)

    # ---- reference network tables ------------------------------------------------------
    def put_refnet(tag: str, table) -> None:
        arrays[f"rn_{tag}_labels"] = _pack_rows(table.labels.basis)
        arrays[f"rn_{tag}_closed"] = _pack_rows(table.closed)
        arrays[f"rn_{tag}_selection"] = np.array(table.selection, dtype=np.int32)
        arrays[f"rn_{tag}_capped"] = np.int64(table.capped_history)

    put_refnet("acceptance", schedule.acceptance)
    put_refnet("sampling", schedule.sampling)
    put_refnet("fidelity", schedule.fidelity)
    arrays["caps_acceptance"] = _pack_rows(schedule.caps_rows["acceptance"])
    arrays["caps_fidelity"] = _pack_rows(schedule.caps_rows["fidelity"])
    arrays["refrec_phys"] = np.array(
        schedule.sampling_records.physical, dtype=np.int32
    )

    # ---- moments / observables ----------------------------------------------------------
    arrays["moment_events"] = _pack_rows(schedule.moment_events)
    arrays["moment_outcomes"] = np.array(schedule.moment_selection_outcomes, dtype=np.int32)
    arrays["obs_x"] = _pack_rows([x for x, _ in schedule.observables])
    arrays["obs_z"] = _pack_rows([z for _, z in schedule.observables])

    # ---- target stage ------------------------------------------------------------------------
    cont = schedule.target_continuation
    arrays["cont_present"] = np.uint8(cont is not None)
    if cont is not None:
        arrays["cont_src_phys"] = np.int64(cont.source_physical)
        arrays["cont_src_magic"] = np.int64(cont.source_magic)
        arrays["cont_tgt_phys"] = np.int64(cont.target_physical)
        # per-generator complete transport frames (StoredFrame x/z rows)
        arrays["cont_xx"] = _pack_rows([f.x for f in cont.x])
        arrays["cont_xz"] = _pack_rows([f.z for f in cont.x])
        arrays["cont_zx"] = _pack_rows([f.x for f in cont.z])
        arrays["cont_zz"] = _pack_rows([f.z for f in cont.z])
    arrays["tnorm"] = np.array(schedule.target_normalization.c, dtype=np.int64)
    arrays["tnorm_power"] = np.int64(schedule.target_normalization.power)
    arrays["traced"] = np.int64(schedule.traced_count)
    arrays["fidelity_common"] = np.uint8(schedule.fidelity_common)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_schedule(path: Path):
    """Rebuild the Schedule from a schedule npz (torch environment).

    The npz is eager-loaded and closed up front: indexing an ``NpzFile``
    re-decompresses the member on *every* read, and several loops below
    (noise actions, histories, controller inputs) slice ``data[key]`` inside
    the loop body — with a lazy NpzFile that cost ~160 s on the real route2
    schedule (273k member reads); on an eager dict the same reads are free."""
    from .mgbits import Bits
    from .mgcontraction import Ket
    from .mgnetwork import BoundarySpec, TracePairingKernel, build_network, Frame
    from .mgexperiment import Callback, ControllerInput, NoiseAction, Schedule, moment_events_static
    from .mgstate import (
        FrameContinuation,
        Location,
        PlanTransport,
        ReferenceNetworkTable,
        ReferenceRecordMap,
        SamplingNetworkPlan,
        SuffixEntry,
    )
    from .mgscalar import Scalar

    z = np.load(path, allow_pickle=False)
    data = {k: z[k] for k in z.files}
    z.close()
    if str(data["format"]) != SCHEDULE_FORMAT:
        raise ValueError(f"unknown schedule format {data['format']}")
    schedule = Schedule()
    schedule.physical = int(data["physical"])
    schedule.magic_slots = int(data["magic_slots"])
    schedule.nrecords = int(data["nrecords"])
    schedule.plan_magic = [int(v) for v in data["plan_magic"]]

    def bits_from(row) -> Bits:
        trimmed = np.trim_zeros(row, "b")
        return Bits(trimmed.astype(np.uint64) if len(trimmed) else np.zeros(0, dtype=np.uint64))

    def rows_from(arr) -> list[Bits]:
        return [bits_from(row) for row in arr]

    magic = list(zip(rows_from(data["net_magic_rows"]), [int(b) for b in data["net_magic_bits"]]))
    exponents = [int(v) for v in data["net_exponents"]]

    def get_net(tag: str):
        p = f"net_{tag}"
        n = int(data[p + "_n"])
        spec = BoundarySpec(
            rows_from(data[p + "_keep"]),
            rows_from(data[p + "_events"]),
            bits_from(data[p + "_x"]),
            bits_from(data[p + "_z"]),
        )
        traced = TracePairingKernel()
        t = traced.clifford
        t.n = n
        t.zero = bool(data[p + "_zero"])
        t.linear = [int(v) for v in data[p + "_linear"]]
        t.upper = rows_from(data[p + "_upper"])
        t.constant = int(data[p + "_constant"])
        t.power = int(data[p + "_power"])
        t.boundary = list(zip(rows_from(data[p + "_boundary"]), [int(b) for b in data[p + "_boundary_bits"]]))
        t.terms = list(zip(rows_from(data[p + "_terms"]), [int(c) for c in data[p + "_terms_c"]]))
        t.output_count = int(data[p + "_output_count"])
        traced.bra = list(zip(rows_from(data[p + "_bra"]), [int(b) for b in data[p + "_bra_bits"]]))
        traced.ket = list(zip(rows_from(data[p + "_ket"]), [int(b) for b in data[p + "_ket_bits"]]))
        physical = int(data[p + "_physical"])
        return build_network(traced, magic, exponents, spec, physical, stable_reference=bool(data[p + "_stable"]))

    schedule.acceptance = ReferenceNetworkTable(
        get_net("acceptance"),
        rows_from(data["rn_acceptance_labels"]),
        rows_from(data["rn_acceptance_closed"]),
        [int(v) for v in data["rn_acceptance_selection"]],
        int(data["rn_acceptance_capped"]),
        int(data["net_acceptance_physical"]),
    )
    schedule.sampling = ReferenceNetworkTable(
        get_net("sampling"),
        rows_from(data["rn_sampling_labels"]),
        rows_from(data["rn_sampling_closed"]),
        [int(v) for v in data["rn_sampling_selection"]],
        int(data["rn_sampling_capped"]),
        int(data["net_sampling_physical"]),
    )
    schedule.sampling_plan = SamplingNetworkPlan(schedule.sampling)
    schedule.sampling_records = ReferenceRecordMap(
        schedule.sampling, [int(v) for v in data["refrec_phys"]]
    )
    schedule.fidelity = ReferenceNetworkTable(
        get_net("fidelity"),
        rows_from(data["rn_fidelity_labels"]),
        rows_from(data["rn_fidelity_closed"]),
        [int(v) for v in data["rn_fidelity_selection"]],
        int(data["rn_fidelity_capped"]),
        int(data["net_fidelity_physical"]),
    )
    schedule.caps_rows["acceptance"] = rows_from(data["caps_acceptance"])
    schedule.caps_rows["fidelity"] = rows_from(data["caps_fidelity"])
    schedule.moment_events = rows_from(data["moment_events"])
    schedule.moment_selection_outcomes = [int(v) for v in data["moment_outcomes"]]
    schedule.observables = list(
        zip(rows_from(data["obs_x"]), rows_from(data["obs_z"]))
    )
    for r in range(len(schedule.observables)):
        schedule.moment_networks.append(get_net(f"moment{r}"))

    transport = PlanTransport()
    names = [str(n) for n in data["loc_names"]]
    for name, index, position in zip(names, data["loc_index"], data["loc_position"]):
        transport.locations[name] = Location(int(index), int(position))
    hw = [int(v) for v in data["hist_wires"]]
    hoff = data["hist_off"]
    for j, w in enumerate(hw):
        transport.histories[w] = [
            (int(op), int(succ))
            for op, succ in zip(data["hist_op"][hoff[j] : hoff[j + 1]], data["hist_succ"][hoff[j] : hoff[j + 1]])
        ]
    sw = [int(v) for v in data["suf_wires"]]
    soff = data["suf_off"]
    suf_xx = rows_from(data["suf_xx"])
    suf_xz = rows_from(data["suf_xz"])
    suf_zx = rows_from(data["suf_zx"])
    suf_zz = rows_from(data["suf_zz"])
    for j, w in enumerate(sw):
        lo, hi = int(soff[j]), int(soff[j + 1])
        transport.suffix[w] = [
            SuffixEntry(int(p), Frame(xx, xz), Frame(zx, zz))
            for p, xx, xz, zx, zz in zip(
                data["suf_pos"][lo:hi], suf_xx[lo:hi], suf_xz[lo:hi], suf_zx[lo:hi], suf_zz[lo:hi]
            )
        ]
    transport.feedback_constant = Frame(
        bits_from(data["fb_x"]), bits_from(data["fb_z"]), int(data["fb_p"])
    )
    transport.protocol_frames = [
        Frame(x, z, 0) for x, z in zip(rows_from(data["pf_x"]), rows_from(data["pf_z"]))
    ]
    transport.recovery_frames = [
        Frame(x, z, 0) for x, z in zip(rows_from(data["rf_x"]), rows_from(data["rf_z"]))
    ]
    if bool(data["cont_present"]):
        transport.continuation = FrameContinuation(
            source_physical=int(data["cont_src_phys"]),
            source_magic=int(data["cont_src_magic"]),
            target_physical=int(data["cont_tgt_phys"]),
            x=[Frame(a, b) for a, b in zip(rows_from(data["cont_xx"]), rows_from(data["cont_xz"]))],
            z=[Frame(a, b) for a, b in zip(rows_from(data["cont_zx"]), rows_from(data["cont_zz"]))],
        )
    schedule.transport = transport.finalize()
    schedule.record_rows = [int(v) for v in data["rec_rows"]]
    rep_names = [str(n) for n in data["rep_names"]]
    schedule.report_anchors = {
        name: (str(a), int(w))
        for name, a, w in zip(rep_names, data["rep_anchor"], data["rep_wire"])
    }
    na_off = data["na_off"]
    anchors = [str(a) for a in data["na_anchor"]]
    reports = [str(r) for r in data["na_report"]]
    for j in range(len(anchors)):
        lo, hi = int(na_off[j]), int(na_off[j + 1])
        gates = [(int(p), int(w)) for p, w in zip(data["na_pauli"][lo:hi], data["na_wire"][lo:hi])]
        schedule.noise_actions.append(NoiseAction(anchors[j], gates, reports[j]))

    schedule.decision_order = list(range(int(data["decisions"])))
    ncb = int(data["cb_count"])
    cbi_off = data["cbi_off"]
    cbi_dec_off = data["cbi_dec_off"]
    cb_out_off = data["cb_out_off"]
    inputs_all = [
        ControllerInput(row, int(c), [int(d) for d in decs])
        for row, c, decs in zip(
            rows_from(data["cbi_records"]),
            data["cbi_constant"],
            [
                data["cbi_dec"][int(cbi_dec_off[j]) : int(cbi_dec_off[j + 1])]
                for j in range(len(cbi_dec_off) - 1)
            ],
        )
    ]
    schedule.callbacks = [
        Callback(
            f"cb{j}",
            inputs_all[int(cbi_off[j]) : int(cbi_off[j + 1])],
            [int(o) for o in data["cb_out"][int(cb_out_off[j]) : int(cb_out_off[j + 1])]],
        )
        for j in range(ncb)
    ]
    schedule.sample_records = [int(v) for v in data["sample_records"]]

    sector = Ket()
    sector.width = int(data["sec_width"])
    sector.base = bits_from(data["sec_base"])
    sector.columns = rows_from(data["sec_cols"])
    sector.linear = [int(v) for v in data["sec_linear"]]
    sector.upper = rows_from(data["sec_upper"])
    sector.power = int(data["sec_power"])
    sector.phase = int(data["sec_phase"])
    schedule.sector_support = sector

    schedule.target_continuation = transport.continuation
    schedule.target_normalization = Scalar(tuple(int(v) for v in data["tnorm"]), int(data["tnorm_power"]))
    schedule.traced_count = int(data["traced"])
    schedule.fidelity_common = bool(data["fidelity_common"])
    return schedule


def snapshots_from_data(data: dict):
    """Section 9.1 capture data (dict, key set = the capture.npz npz key set) -> (shots, observed, data).

    In-memory passthrough: the bench passthrough mode hands the stream payload dict (same
    shape as the npz key set) to this function as-is (no disk round-trip); load_snapshots (an on-disk
    path) is a thin wrapper over it -- one parsing code path, so the memory and on-disk arms are bitwise identical. data is not modified here."""
    from .mgbits import Bits
    from .mgexperiment import Snapshot

    n = data["k_noise"].shape[0]
    rounds = data["round_kind"].shape[1]
    word_len = data["round_word_len"]
    word_bytes = data["round_word_bytes"]
    shots = []
    observed = []
    for i in range(n):
        k = int(data["k_noise"][i])
        off = data["noise_selected_off"]
        selected = [int(v) for v in data["noise_selected_flat"][int(off[i]) : int(off[i + 1])]]
        if len(selected) != k:
            raise ValueError(f"capture shot {i}: k_noise {k} != flat segment {len(selected)}")
        decisions = [int(v) for v in data["controller_bits"][i] if v >= 0]
        sector = Bits(int.from_bytes(bytes(data["sector_bytes"][i]), "little"))
        words = []
        obs = []
        for j in range(rounds):
            if data["round_kind"][i, j] < 0:
                words.append(Bits(0))
                obs.append([])
                continue
            nbytes = int(word_len[i, j])
            start = int(word_len[:i].sum() + word_len[i, :j].sum())
            words.append(Bits(int.from_bytes(bytes(word_bytes[start : start + nbytes]), "little")))
            olen = int(data["round_obs_len"][i, j])
            ostart = int(data["round_obs_len"][:i].sum() + data["round_obs_len"][i, :j].sum())
            obs.append([int(v) for v in data["round_obs_bytes"][ostart : ostart + olen]])
        shots.append(Snapshot(selected, decisions, sector, words))
        observed.append(obs)
    return shots, observed, data


def load_snapshots(path: Path):
    """capture.npz (a real capture written to disk) -> Snapshots.

    Also returns the redundancy arrays for the step-2/3 consistency checks."""
    # eager-load + close: an open NpzFile keeps the zip handle, and on Windows
    # that blocks any concurrent os.replace over the same path (a producer
    # may rewrite tail chunks while a reader streams them)
    z = np.load(path, allow_pickle=False)
    data = {k: z[k] for k in z.files}
    z.close()
    return snapshots_from_data(data)
