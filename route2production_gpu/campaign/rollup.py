# -*- coding: utf-8 -*-
"""Super-wave rollup merger: merges several waves (--production-out
directories) into one settle-able rollup directory; products are renumbered chunk_{i:06d}.npz.

Why renumbering is needed: every wave numbers its chunks from 0 (the bench writes
chunks/chunk_{i:06d}.npz), so chunks of different waves share names; the merge directory gives
them one global index chunk_{i:06d}.npz in registration order. settle.chunk_files uses
sorted(glob), so the zero padding keeps lexicographic order equal to numeric order. Source
chunks are matched by parse_chunk_index, which also accepts unpadded names chunk_{ci}.npz
(lexicographically chunk_10 sorts before chunk_2; the tests use such names).

Semantics follow switching run_formal.merge_shards: single writer, re-entrant, an
already-present index is compared by array content (the timing fields relay_cpu_s/soft_cpu_s
are not compared, route2_magna.NONDETERMINISTIC_FIELDS); _COMPLETE only when complete and settle passes; any error -> rc 2, no settlement, no _COMPLETE.

Campaign discipline: one wave, one seed, one directory -
wave identity = seed; two waves sharing a seed are rejected (production-out chunk file names
carry no seed, so mixed seeds in one directory would silently blend batches; a same-seed
duplicate would double-count samples); wave order = first-merge registration order (append-only, merged-wave offsets never move); waves whose manifest identity (params model keys + circuit) disagrees are rejected.

Identity (two layers, see campaign.identity): the merge gate compares only the A layer (algo_sha and
its components, plus the model keys and circuit read back from the manifest); a missing or
inconsistent A layer is rejected. The B layer (build fingerprints) is deduplicated by sha into rollup.json builds/build_diffs - recorded, never blocking.

Usage (cwd = repository root):
  python -m route2production_gpu.campaign.rollup merge <rollup_dir> --wave <dir>[=<wave_id>] [--wave ...]
                         [--copy] [--no-settle] [--allow-partial] [--base-seed S]
  python -m route2production_gpu.campaign.rollup verify <rollup_dir>
Exit codes: 0 = success (or skipped via an existing _COMPLETE); 2 = rejected/error found (no _COMPLETE written).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from route2production_gpu.config import campaign as CC

from . import common
from . import identity as _ident

ROLLUP_KIND = "bc_campaign_rollup"
ROLLUP_VERSION = 1


# =====================================================================================
# Registry (rollup.json): append-only wave order; re-entry = fill gaps/verify against the registry
# =====================================================================================
def load_registry(rollup_dir: Path) -> dict | None:
    f = Path(rollup_dir) / "rollup.json"
    if not f.is_file():
        return None
    reg = json.loads(f.read_text(encoding="utf-8"))
    if reg.get("kind") != ROLLUP_KIND:
        raise RuntimeError(f"{f}: not a campaign rollup registry (kind={reg.get('kind')!r})")
    return reg


def save_registry(rollup_dir: Path, reg: dict) -> None:
    common.atomic_write_json(Path(rollup_dir) / "rollup.json", reg)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# =====================================================================================
# Wave-side pre-checks: manifest, completeness, corruption
# =====================================================================================
def scan_wave(run_dir: Path, allow_partial: bool) -> dict:
    """Read the wave manifest + scan chunks/. Returns {manifest, seed, shots, chunk, n_chunks,
    chunks: [(ci, path)], missing: [ci], problems: [str]}. Corrupt chunks are not read here
    (they are read one by one during the merge and accounted at the copy site); only plan completeness and naming are checked."""
    man = common.read_manifest(run_dir)
    P = man["params"]
    shots, chunk = int(P["shots"]), int(P["chunk"])
    want = common.expected_n_chunks(shots, chunk)
    items, problems = common.scan_wave_chunks(run_dir)
    present = dict(items)
    missing = sorted(set(range(want)) - set(present))
    extra = sorted(set(present) - set(range(want)))
    if extra:
        problems += [f"chunk_{ci}: out of range (expected [0, {want}))" for ci in extra]
    if missing and not allow_partial:
        problems.append(f"missing {len(missing)} chunks: {_ranges(missing)[:8]} (plan total {want})")
    ident = common.manifest_identity(man, run_dir)          # ChunkError = contradictory A-layer sources
    problems += common.identity_problems(ident)
    if ident["algo"] is None and ident.get("core") is not None:
        problems += common.bench_result_problems(run_dir, shots)   # bench-only wave: the bench must have passed
    builds = common.read_identity(man, run_dir)["builds"]
    return {"manifest": man, "seed": int(P["seed"]), "shots": shots, "chunk": chunk,
            "n_chunks": want, "chunks": items, "missing": missing, "problems": problems,
            "ident": ident, "builds": builds}


def _ranges(idx: list[int]) -> list[str]:
    """Index list -> range string (run_formal.chunk_ranges semantics, self-contained)."""
    out = []
    for i in idx:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [f"{a}" if a == b else f"{a}-{b}" for a, b in out]


# =====================================================================================
# Main merge flow
# =====================================================================================
def _spec_dir(spec) -> Path:
    s = spec[0] if isinstance(spec, tuple) else str(spec)
    return Path(s.partition("=")[0])


def detect_mode(wave_specs) -> str:
    """auto mode detection: all wave dirs have wave files -> "reduced"; none -> "chunks"; mixed -> ValueError."""
    flags = set()
    for spec in wave_specs:
        d = _spec_dir(spec)
        try:
            flags.add(d.is_dir() and common.locate_in_run(d, CC.WAVE_REDUCED_NAME) is not None)
        except common.ChunkError:
            flags.add(True)
    if flags == {True}:
        return "reduced"
    if flags == {False} or not flags:
        return "chunks"
    raise ValueError("wave directories mix wave-file form and plain-chunk form; pass --mode explicitly")


def merge(rollup_dir: Path, wave_specs: list[tuple[str, str | None]], *, link: bool = True,
          do_settle: bool = True, allow_partial: bool = False, base_seed: int | None = None,
          mode: str = "auto") -> int:
    """mode: "reduced" = merge by wave files (the production default storage); "chunks" = merge by
    renumbering complete chunks (the source logic; full storage/golden); "auto" = decide from the wave directory contents."""
    if mode == "auto":
        try:
            mode = detect_mode(wave_specs)
        except ValueError as e:
            print(f"[abort] {e}")
            return 2
    if mode == "reduced":
        return merge_reduced(rollup_dir, wave_specs, link=link, do_settle=do_settle, base_seed=base_seed)
    if mode != "chunks":
        print(f"[abort] unknown mode {mode!r}")
        return 2
    rollup_dir = Path(rollup_dir)
    # ---- 1. scan all waves, check identity/seed discipline first (any rejection writes nothing) ----
    waves: list[dict] = []
    errs: list[str] = []
    seen_seeds: dict[int, str] = {}
    for spec in wave_specs:
        s = spec[0] if isinstance(spec, tuple) else str(spec)   # CLI passes str; library callers may pass (str, id)
        d, _, wid = s.partition("=")                    # separator '=' because Windows drive letters contain ':'
        run_dir = Path(d)
        if not run_dir.is_dir():
            errs.append(f"{run_dir}: wave directory does not exist")
            continue
        wid = wid or None
        try:
            w = scan_wave(run_dir, allow_partial)
        except common.ChunkError as e:
            errs.append(str(e))
            continue
        w["dir"], w["wave_id"] = str(run_dir), wid
        waves.append(w)
    if errs:
        print("[abort] " + "\n  ".join(errs))
        return 2
    if not waves:
        print("[abort] no wave directories given")
        return 2
    # Same directory mounted twice: two wave_ids with the same seed+directory fool
    # the seed check, and double copies = double counting. Deduplicate by resolved path; any duplicate is rejected.
    seen_dirs: dict[str, str] = {}
    for w in waves:
        r = str(Path(w["dir"]).resolve())
        if r in seen_dirs:
            errs.append(f"{w['dir']}: same directory as {seen_dirs[r]} (duplicate mount = same wave twice,"
                        "double-count guard), rejected")
        seen_dirs[r] = str(w["dir"])
    for w in waves:
        if w["seed"] in seen_seeds and seen_seeds[w["seed"]] != w["dir"]:
            errs.append(f"{w['dir']}: seed {w['seed']} duplicates {seen_seeds[w['seed']]}"
                        "(one wave one seed discipline: merging two same-seed waves = double-counted samples, rejected)")
        seen_seeds.setdefault(w["seed"], w["dir"])
        if w["problems"]:
            errs += [f"{w['dir']}: {p}" for p in w["problems"]]
    if errs:
        print("[abort] wave pre-checks failed (nothing written):\n  " + "\n  ".join(errs))
        return 2
    # ---- 2. open/init the registry (re-entry: an existing _COMPLETE means skip) ----
    reg = load_registry(rollup_dir)
    if reg is not None and (rollup_dir / "_COMPLETE").exists():
        print(f"[skip] {rollup_dir} already has _COMPLETE, nothing to do")
        return 0
    if reg is None:
        if rollup_dir.exists() and any(rollup_dir.iterdir()):
            print(f"[abort] {rollup_dir} exists and is non-empty but has no rollup.json (not a merge directory of this tool), rejected")
            return 2
        reg = {"kind": ROLLUP_KIND, "version": ROLLUP_VERSION, "created": now_iso(),
               "identity": waves[0]["ident"], "builds": {},
               "waves": [], "notes": "wave order = first-merge registration order (append-only); chunk_{i:06d} renumbering;"
                                      "identity = A layer (blocking), builds = B layer (record only)"}
    ref_ident = reg["identity"]
    existing = {w["wave_id"]: w for w in reg["waves"] if w["wave_id"] is not None}
    # Wave order and offsets: registered waves keep their slots (re-entry never re-registers); new waves append in the given order
    order: list[dict] = [dict(w) for w in reg["waves"]]
    reg_dirs = {str(Path(w["dir"]).resolve()) for w in order}
    for w in waves:
        if w["wave_id"] in existing:
            e = existing[w["wave_id"]]
            if Path(e["dir"]).resolve() != Path(w["dir"]).resolve() or e["seed"] != w["seed"]:
                errs.append(f"{w['dir']}: wave_id {w['wave_id']!r} already registered as {e['dir']} (seed {e['seed']}), mismatch")
            continue
        if str(Path(w["dir"]).resolve()) in reg_dirs:
            errs.append(f"{w['dir']}: directory already registered under another wave_id (duplicate mount ="
                        "same wave twice, double-count guard), rejected")
            continue
        d = common.identity_diffs(w["ident"], ref_ident, w["dir"], "rollup registered identity")
        if d:
            errs += d
            continue
        order.append({k: w[k] for k in ("dir", "seed", "shots", "chunk", "n_chunks", "wave_id", "missing")})
    if errs:
        print("[abort] wave registration/identity checks failed (nothing written):\n  " + "\n  ".join(errs))
        return 2
    # Recompute offsets (append-only => a registered wave's offset must match the registry, else the directory was tampered with)
    off = 0
    for w in order:
        if "offset" in w and w["offset"] != off:
            print(f"[abort] registry offset mismatch ({w['dir']} records {w['offset']}, wave order implies {off});"
                  "wave order was altered, rejected (re-create the directory)")
            return 2
        w["offset"] = off
        off += int(w["n_chunks"])
    for w in waves:                                      # attach offsets to the scanned entries (for the copy loop;
        rd = Path(w["dir"]).resolve()                    # pair by directory: without wave_id several are None and pairing by id would stack them all at offset 0)
        e = next(x for x in order if Path(x["dir"]).resolve() == rd)
        w["offset"] = int(e["offset"])
    # ---- 3. copy chunks wave by wave (re-entry: same index already present -> content compare; bad chunk -> account, no _COMPLETE) ----
    (rollup_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (rollup_dir / "waves").mkdir(exist_ok=True)
    bad: list[str] = []
    for w in waves:
        P = w["manifest"]["params"]
        nring = int(w["manifest"]["circuit"]["num_rings"])
        copied = same = wbad = 0
        for ci, src in w["chunks"]:
            gi = w["offset"] + ci
            dst = rollup_dir / "chunks" / common.chunk_name_padded(gi)
            if dst.exists():
                try:
                    a = common.load_chunk_checked(src, P, nring)[0]
                    b = common.load_chunk_checked(dst, P, nring)[0]
                except common.ChunkError as e:
                    bad.append(str(e)); wbad += 1
                    continue
                if common.same_chunk_content(a, b):
                    same += 1
                else:
                    bad.append(f"{src.name}@{w['dir']} -> {dst.name}: content differs from the same-index chunk already in the target")
                    wbad += 1
                continue
            try:
                common.load_chunk_checked(src, P, nring)            # validate before copying (five invariants)
            except common.ChunkError as e:
                bad.append(str(e)); wbad += 1
                continue
            tmp = dst.with_name(dst.name + ".tmp.npz")
            _place(src, tmp, link)
            os.replace(tmp, dst)
            copied += 1
        # wave-level provenance + timing (renumbered)
        shutil.copyfile(Path(w["dir"]) / "manifest.json",
                        rollup_dir / "waves" / f"{_wave_tag(w['wave_id'], w['seed'])}.manifest.json")
        _append_timing(rollup_dir, w)
        e = next(x for x in order if x["wave_id"] == w["wave_id"])
        e["merged"] = wbad == 0 and not w["missing"]
        print(f"[merge] {_wave_tag(w['wave_id'], w['seed'])} ← {w['dir']}:"
              f" newly copied {copied}, already present and identical {same}" + (f", errors {wbad}" if wbad else ""), flush=True)
    reg["waves"] = order
    reg["builds"] = common.merge_builds(reg.get("builds"), *(w["builds"] for w in waves))
    reg["build_diffs"] = _ident.build_diffs(reg["builds"])
    if len(reg["builds"]) > 1:
        print(f"[build] B layer: {len(reg['builds'])} build fingerprints (record only, never blocking):"
              + "; ".join(reg["build_diffs"][:6]), flush=True)
    save_registry(rollup_dir, reg)
    if bad:
        print("[abort] merge found errors (no settlement, no _COMPLETE; fix/recompute then rerun to resume):\n  " + "\n  ".join(bad))
        return 2
    # ---- 4. merged manifest + completeness + settle + _COMPLETE ----
    total_shots = sum(int(w["shots"]) for w in order)
    total_chunks = sum(int(w["n_chunks"]) for w in order)
    present = {common.parse_chunk_index(f.name) for f in (rollup_dir / "chunks").iterdir()
               if common.parse_chunk_index(f.name) is not None}
    missing_g = sorted(set(range(total_chunks)) - present)
    m0 = waves[0]["manifest"]
    man = dict(m0)
    man["params"] = {**m0["params"], "shots": total_shots, "seed": int(base_seed or m0["params"]["seed"])}
    man["identity"] = common.merged_identity_record(reg["identity"], reg["builds"])
    man["campaign"] = {"kind": ROLLUP_KIND, "version": ROLLUP_VERSION,
                       "waves": [{k: w[k] for k in ("wave_id", "seed", "dir", "n_chunks", "offset", "shots")}
                                 for w in order],
                       "naming": "bench product name chunk_{i:06d} per wave (unpadded chunk_{ci} also accepted) -> merge directory "
                                  "renumbers to a global chunk_{i:06d} (zero padding keeps settle's sorted-glob order numeric)",
                       "notes": "wave identity = seed; one wave one seed one directory; merging is idempotent and re-entrant"}
    common.atomic_write_json(rollup_dir / "manifest.json", man)
    extra = None
    if missing_g:
        extra = {"merge": {"missing_chunks": len(missing_g),
                           "missing_chunk_ranges": _ranges(missing_g),
                           "waves": len(order)}}
        print(f"[partial] {rollup_dir}: missing {len(missing_g)} chunks ({_ranges(missing_g)[:8]});"
              "registered only, no settlement, no _COMPLETE", flush=True)
        save_registry(rollup_dir, reg)
        return 0
    if do_settle:
        settle, _ = common.settle_shared()
        s = settle.write_summary(rollup_dir, extra=None)
        print(f"[settle] N={s['N']} chunks={s['chunks_done']} → {rollup_dir}/summary.json", flush=True)
        if s["N"] != total_shots or s["chunks_done"] != total_chunks:
            print(f"[abort] merged sample count {s['N']}/chunk count {s['chunks_done']} differs from the plan "
                  f"{total_shots}/{total_chunks}; _COMPLETE not written")
            return 2
    if not do_settle:
        # --no-settle: merge complete but no _COMPLETE (settlement is part of the second-stage contract; a rerun re-checks + settles)
        reg["complete"] = "merged_no_settle"
        save_registry(rollup_dir, reg)
        print(f"[done] {rollup_dir}: {len(order)} waves merged ({total_chunks} chunks; --no-settle,"
              "no settlement, no _COMPLETE)")
        return 0
    reg["complete"] = True
    save_registry(rollup_dir, reg)
    (rollup_dir / "_COMPLETE").write_text(
        f"{rollup_dir.name} complete {now_iso()} ({len(order)} waves, {total_chunks} chunks,"
        f"{total_shots} shots)\n", encoding="utf-8", newline="\n")
    print(f"[done] {rollup_dir}: {len(order)} waves merged, {total_chunks} chunks, _COMPLETE written")
    return 0


# =====================================================================================
# Wave-file merging (one wave_reduced.npz per wave; merging and re-slicing go through wave files)
# =====================================================================================
def scan_wave_reduced(run_dir: Path) -> dict:
    """Read a wave directory's manifest, wave file and _COMPLETE, and self-check. -> dict (with problems)."""
    man = common.read_manifest(run_dir)
    P = man["params"]
    shots, chunk = int(P["shots"]), int(P["chunk"])
    problems: list[str] = []
    rp = common.locate_in_run(run_dir, CC.WAVE_REDUCED_NAME)
    info: dict = {}
    if rp is None:
        problems.append(f"no wave file {CC.WAVE_REDUCED_NAME}")
    else:
        info, pr = common.check_wave_reduced(rp, shots=shots, chunk=chunk, min_layer=int(P["min_layer"]))
        problems += pr
    mk = Path(run_dir) / CC.WAVE_COMPLETE_MARKER
    m = {}
    if not mk.is_file():
        # A wave written by the bench alone has no marker: the wave file is written last, right
        # after the bench result, so a passing bench result plus a self-consistent wave file is complete.
        problems += common.bench_result_problems(run_dir, shots)
    else:
        try:
            m = json.loads(mk.read_text(encoding="utf-8"))
            if info and m.get("chunk_digest_sha") != info.get("chunk_digest_sha"):
                problems.append("_COMPLETE chunk_digest_sha disagrees with the wave file (it was altered after completion)")
        except ValueError:
            problems.append("_COMPLETE failed to parse")
    ident = common.manifest_identity(man, run_dir)
    problems += common.identity_problems(ident)
    builds = common.read_identity(man, run_dir)["builds"]
    return {"manifest": man, "seed": int(P["seed"]), "shots": shots, "chunk": chunk,
            "n_chunks": common.expected_n_chunks(shots, chunk), "reduced": rp, "info": info,
            "kind": m.get("kind", "plan"), "replaces": m.get("replaces"),
            "marker_wave_id": m.get("wave_id"),
            "problems": problems, "ident": ident, "builds": builds}


def merge_reduced(rollup_dir: Path, wave_specs, *, link: bool = True, do_settle: bool = True,
                  base_seed: int | None = None) -> int:
    """Merge by wave files: A-layer gate + same-seed/same-directory rejection + per-wave-file self-checks;
    settlement is delegated to campaign.settle_hist; when absent, merge only, no _COMPLETE."""
    rollup_dir = Path(rollup_dir)
    waves, errs = [], []
    for spec in wave_specs:
        s = spec[0] if isinstance(spec, tuple) else str(spec)
        d, _, wid = s.partition("=")
        run_dir = Path(d)
        if not run_dir.is_dir():
            errs.append(f"{run_dir}: wave directory does not exist")
            continue
        try:
            w = scan_wave_reduced(run_dir)
        except common.ChunkError as e:
            errs.append(str(e))
            continue
        w["dir"], w["wave_id"] = str(run_dir), (wid or w.get("marker_wave_id"))
        waves.append(w)
    if not errs and not waves:
        errs.append("no wave directories given")
    seen_dirs, seen_seeds = {}, {}
    for w in waves:
        r = str(Path(w["dir"]).resolve())
        if r in seen_dirs:
            errs.append(f"{w['dir']}: same directory as {seen_dirs[r]} (duplicate mount = same wave twice), rejected")
        seen_dirs[r] = w["dir"]
        if w["seed"] in seen_seeds:
            errs.append(f"{w['dir']}: seed {w['seed']} duplicates {seen_seeds[w['seed']]}"
                        "(one wave one seed discipline: merging two same-seed waves = double-counted samples, rejected)")
        seen_seeds.setdefault(w["seed"], w["dir"])
        errs += [f"{w['dir']}: {p}" for p in w["problems"]]
    if errs:
        print("[abort] wave pre-checks failed (nothing written):\n  " + "\n  ".join(errs))
        return 2
    reg = load_registry(rollup_dir)
    if reg is not None and (rollup_dir / "_COMPLETE").exists():
        print(f"[skip] {rollup_dir} already has _COMPLETE, nothing to do")
        return 0
    if reg is None:
        if rollup_dir.exists() and any(rollup_dir.iterdir()):
            print(f"[abort] {rollup_dir} exists and is non-empty but has no rollup.json, rejected")
            return 2
        reg = {"kind": ROLLUP_KIND, "version": ROLLUP_VERSION, "mode": "reduced", "created": now_iso(),
               "identity": waves[0]["ident"], "builds": {}, "waves": [],
               "notes": "wave-file merge (wave_reduced.npz); identity = A layer (blocking), builds = B layer (record only)"}
    if reg.get("mode") != "reduced":
        print(f"[abort] {rollup_dir} is a {reg.get('mode', 'chunks')}-form rollup; wave files cannot be merged into it")
        return 2
    by_seed = {int(e["seed"]): e for e in reg["waves"]}
    new = []
    for w in waves:
        e = by_seed.get(w["seed"])
        if e is not None:
            if Path(e["dir"]).resolve() != Path(w["dir"]).resolve() or \
                    e["chunk_digest_sha"] != w["info"]["chunk_digest_sha"]:
                errs.append(f"{w['dir']}: seed {w['seed']} already registered as {e['dir']} (chunk_digest_sha "
                            f"{e['chunk_digest_sha'][:12]}...), mismatch")
            continue
        d = common.identity_diffs(w["ident"], reg["identity"], w["dir"], "rollup registered identity")
        if d:
            errs += d
            continue
        new.append(w)
    if errs:
        print("[abort] wave registration/identity checks failed (nothing written):\n  " + "\n  ".join(errs))
        return 2
    (rollup_dir / "waves").mkdir(parents=True, exist_ok=True)
    for w in new:
        tag = _wave_tag(w["wave_id"], w["seed"])
        if (rollup_dir / "waves" / tag).exists():
            tag = f"{tag}_s{w['seed']}"
        dst = rollup_dir / "waves" / tag
        dst.mkdir()
        tmp = dst / (CC.WAVE_REDUCED_NAME + ".tmp")
        _place(Path(w["reduced"]), tmp, link)
        os.replace(tmp, dst / CC.WAVE_REDUCED_NAME)
        shutil.copyfile(common.locate_in_run(w["dir"], "manifest.json"), dst / "manifest.json")
        side = Path(w["dir"]) / CC.IDENTITY_SIDECAR
        if side.is_file():
            shutil.copyfile(side, dst / CC.IDENTITY_SIDECAR)
        marker = Path(w["dir"]) / CC.WAVE_COMPLETE_MARKER
        if marker.is_file():
            shutil.copyfile(marker, dst / CC.WAVE_COMPLETE_MARKER)
        else:                                            # bench-only wave: keep its passing result as the completion record
            shutil.copyfile(common.locate_in_run(w["dir"], "result.npz"), dst / "result.npz")
        reg["waves"].append({"wave_id": w["wave_id"], "seed": w["seed"], "dir": w["dir"], "tag": tag,
                             "kind": w["kind"], "replaces": w["replaces"],
                             "shots": w["shots"], "n_chunks": w["n_chunks"],
                             "n_accepted": w["info"]["n_accepted"],
                             "n_cap_hit": w["info"]["n_cap_hit"],
                             "chunk_digest_sha": w["info"]["chunk_digest_sha"]})
        print(f"[merge] {tag} ← {w['dir']}(seed {w['seed']},{w['shots']} shots)", flush=True)
    reg["builds"] = common.merge_builds(reg.get("builds"), *(w["builds"] for w in waves))
    reg["build_diffs"] = _ident.build_diffs(reg["builds"])
    if len(reg["builds"]) > 1:
        print(f"[build] B layer: {len(reg['builds'])} build fingerprints (record only, never blocking):"
              + "; ".join(reg["build_diffs"][:6]), flush=True)
    save_registry(rollup_dir, reg)
    total_shots = sum(int(e["shots"]) for e in reg["waves"])
    total_chunks = sum(int(e["n_chunks"]) for e in reg["waves"])
    ordered = sorted(reg["waves"], key=lambda e: int(e["seed"]))
    # sum the per-wave cap-hit shot counts; if any wave lacks the record (registry entries without n_cap_hit) the total is None - never guess 0
    caps = [e.get("n_cap_hit") for e in ordered]
    n_cap_total = None if any(c is None for c in caps) else int(sum(int(c) for c in caps))
    m0 = waves[0]["manifest"]
    man = dict(m0)
    man["params"] = {**m0["params"], "shots": total_shots,
                     "seed": int(base_seed if base_seed is not None else ordered[0]["seed"])}
    man["identity"] = common.merged_identity_record(reg["identity"], reg["builds"])
    man["campaign"] = {"kind": ROLLUP_KIND, "version": ROLLUP_VERSION, "mode": "reduced",
                       "waves": [{k: e.get(k) for k in ("wave_id", "seed", "tag", "kind", "replaces", "shots",
                                                        "n_chunks", "n_accepted", "n_cap_hit",
                                                        "chunk_digest_sha")}
                                 for e in ordered],
                       "n_cap_hit_total": n_cap_total,
                       "chunk_digest_sha_total": common.chunk_digest_list_sha(
                           [e["chunk_digest_sha"] for e in ordered]),
                       "notes": "one wave file waves/<tag>/wave_reduced.npz per wave; chunk_digest_sha = total sha of that wave's chunk_digest "
                                 "list; chunk_digest_sha_total = total sha over per-wave values sorted by seed;"
                                 "n_cap_hit = that wave's Relay cap-hit frozen shots, n_cap_hit_total = sum over waves"}
    common.atomic_write_json(rollup_dir / "manifest.json", man)
    if not do_settle:
        reg["complete"] = "merged_no_settle"
        save_registry(rollup_dir, reg)
        print(f"[done] {rollup_dir}: {len(reg['waves'])} wave files merged (--no-settle, no _COMPLETE)")
        return 0
    try:
        from . import settle_hist                       # noqa: PLC0415 (settles; merge only when absent)
    except ImportError:
        settle_hist = None
    fn = getattr(settle_hist, "write_summary", None)
    if fn is None:
        reg["complete"] = "merged_no_settle"
        save_registry(rollup_dir, reg)
        print(f"[done] {rollup_dir}: {len(reg['waves'])} wave files merged; campaign.settle_hist absent,"
              "no settlement, no _COMPLETE")
        return 0
    summ = fn(rollup_dir)
    if int(summ.get("N", -1)) != total_shots:
        print(f"[abort] settle_hist settled N={summ.get('N')} != merged shots {total_shots}; _COMPLETE not written")
        return 2
    reg["complete"] = True
    save_registry(rollup_dir, reg)
    (rollup_dir / "_COMPLETE").write_text(
        f"{rollup_dir.name} complete {now_iso()} ({len(reg['waves'])} waves, {total_chunks} chunks,"
        f"{total_shots} shots,chunk_digest_sha_total {man['campaign']['chunk_digest_sha_total']})\n",
        encoding="utf-8", newline="\n")
    print(f"[done] {rollup_dir}: {len(reg['waves'])} wave files merged and settled, _COMPLETE written")
    return 0


def _wave_tag(wid, seed: int) -> str:
    return f"w{wid}" if wid is not None else f"seed{seed}"


def _place(src: Path, tmp: Path, link: bool) -> None:
    """src -> tmp (hardlink preferred, falling back to copy across filesystems; tmp+replace means visible = complete)."""
    if link:
        try:
            os.link(src, tmp)
            return
        except OSError:
            pass
    shutil.copyfile(src, tmp)


def _append_timing(rollup_dir: Path, w: dict) -> None:
    """Renumber a wave's timing.jsonl rows (chunk: ci -> offset+ci) and append them to rollup/timing.jsonl.
    Idempotent: deduplicated by global chunk number (last one wins, same semantics as settle.timing_stats)."""
    src = Path(w["dir"]) / "timing.jsonl"
    if not src.is_file():
        return
    rows = {}
    f = Path(rollup_dir) / "timing.jsonl"
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["chunk"]] = r
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            r["chunk"] = w["offset"] + int(r["chunk"])
            rows[r["chunk"]] = r
    common.atomic_write_text(f, "".join(json.dumps(rows[k], ensure_ascii=False) + "\n"
                                        for k in sorted(rows)))


# =====================================================================================
# verify: touches no files; checks registry/manifest/products/(_COMPLETE vs the settle summary)
# =====================================================================================
def verify(rollup_dir: Path) -> int:
    reg = load_registry(rollup_dir)
    if reg is None:
        print(f"[abort] {rollup_dir}: no rollup.json")
        return 2
    man = common.read_manifest(rollup_dir)
    total_chunks = sum(int(w["n_chunks"]) for w in reg["waves"])
    total_shots = sum(int(w["shots"]) for w in reg["waves"])
    problems = []
    if int(man["params"]["shots"]) != total_shots:
        problems.append(f"manifest shots {man['params']['shots']} != registry {total_shots}")
    items, scan_problems = common.scan_wave_chunks(rollup_dir)
    present = {ci for ci, _ in items}
    missing = sorted(set(range(total_chunks)) - present)
    if missing:
        problems.append(f"missing {len(missing)} chunks: {_ranges(missing)[:8]}")
    if scan_problems:
        problems += scan_problems
    off = 0
    for w in reg["waves"]:
        if w["offset"] != off:
            problems.append(f"wave {w['wave_id']!r} offset {w['offset']} != order-implied {off}")
        off += int(w["n_chunks"])
        if not Path(w["dir"]).is_dir():
            problems.append(f"wave directory {w['dir']} missing (check only, not blocking)")
    comp = (rollup_dir / "_COMPLETE").exists()
    if problems:
        print("[verify] problems:\n  " + "\n  ".join(problems))
        return 2
    print(f"[verify] {rollup_dir} OK: {len(reg['waves'])} waves/{total_chunks} chunks/{total_shots} shots,"
          f"_COMPLETE={'yes' if comp else 'no (partial)'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge", help="merge wave directories (idempotent, re-entrant)")
    m.add_argument("rollup_dir")
    m.add_argument("--wave", action="append", required=True, metavar="DIR[=WAVE_ID]",
                   help="wave directory (--production-out product); repeatable; WAVE_ID is used for registration and naming only"
                        "(separator '='; Windows drive paths contain ':')")
    m.add_argument("--copy", action="store_true", help="do not hardlink; force a copy")
    m.add_argument("--no-settle", action="store_true", help="skip settle (merge without settling)")
    m.add_argument("--allow-partial", action="store_true", help="allow waves with missing chunks (register only, no settlement)")
    m.add_argument("--base-seed", type=int, default=None, help="seed recorded in the merged manifest (default: first wave)")
    m.add_argument("--mode", choices=["auto", "reduced", "chunks"], default="auto",
                   help="reduced = merge by wave files (production default); chunks = renumber complete chunks (full storage/golden)")
    v = sub.add_parser("verify", help="check the registry and products only")
    v.add_argument("rollup_dir")
    args = ap.parse_args(argv)
    if args.cmd == "merge":
        return merge(Path(args.rollup_dir), args.wave, link=not args.copy,
                     do_settle=not args.no_settle, allow_partial=args.allow_partial,
                     base_seed=args.base_seed, mode=args.mode)
    return verify(Path(args.rollup_dir))


if __name__ == "__main__":
    sys.exit(main())
