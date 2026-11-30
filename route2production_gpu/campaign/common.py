# -*- coding: utf-8 -*-
"""Campaign utility layer: product layout/naming, chunk validation, atomic writes,

Depends only on numpy + the standard library; settle/acceptance_curve are lazily imported
only where a bitwise-identical formula is required (Wilson interval, _select_index, TARGETS),
bootstrapping the paths to switching and decoder_soft_output_filter; failures raise readable errors (never a silent fallback to home-grown formulas - formula drift would break the gold standard).

Key data structures:

TauTable  A "tau stepping table" = the hierarchical counterpart of the sweep that
          settle.write_summary_route2 performs (via sweep_prob). Rows are the deduplicated
          descending tau values of one confidence; each row carries the counts and
          compensated sums over {conf >= tau} within the wave (n_keep, sum f, sum f^2,
          plus per-ring sums/columns). Every settle curve number on a tau row is a deterministic function of these quantities, which are additive under any wave partition: merging = row-wise addition on the union tau grid.

Comp2     A double-double (hi, lo) compensated sum: hierarchical summation error is
          pressed down to O(n * 2^-106 * sum|x|), i.e. zero error at float64 granularity (proof in the report's algebraic identities section).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from route2production_gpu import _paths
from route2production_gpu.config import campaign as CC

HERE = Path(__file__).resolve().parent
#: The two settle dependency roots (paths are managed solely by _paths; MAGNA_CAMPAIGN_CODE_ROOT is not read).
_SWITCHING, _DECODER = _paths.DEP_ROOTS


def switching_paths() -> tuple[Path, Path]:
    """(switching, decoder_soft_output_filter) - the two settle dependency roots."""
    return _SWITCHING, _DECODER


def bootstrap_switching() -> None:
    """Insert the settle dependencies into sys.path (idempotent; the sole implementation
    lives in _paths.ensure_deps). Afterwards `from run import settle` / `import acceptance_curve` work from any cwd."""
    _paths.ensure_deps()


#: Functions that must stay bitwise formula-identical with settle are imported from the production modules (guards against formula drift).
def settle_shared():
    """-> (settle module, acceptance_curve module). Lazy import; readable error on failure."""
    bootstrap_switching()
    try:
        from run import settle as _settle            # noqa: PLC0415
        import acceptance_curve as _ac               # noqa: PLC0415
    except Exception as e:                            # noqa: BLE001 (path/dependency error: report clearly)
        raise RuntimeError(
            f"campaign tools need settle / acceptance_curve from switching (import failed: {e});"
            f"expected {_SWITCHING} and {_DECODER} (this file is at {HERE})") from e
    return _settle, _ac


# =====================================================================================
# Product directories: naming and scanning (the bench writes chunk_{i:06d}; unpadded chunk_{ci} names are
# also parsed, by integer index, because settle's sorted glob would misorder them)
# =====================================================================================
def chunk_name_padded(i: int) -> str:
    """Target name inside a rollup merge directory (run_formal precedent chunk_{i:06d}.npz)."""
    return f"chunk_{i:06d}.npz"


def parse_chunk_index(name: str) -> int | None:
    """chunk_{ci}.npz / chunk_{ci}.tmp.npz -> ci; other patterns -> None. Parsed as an integer, never lexicographically."""
    if not name.startswith("chunk_"):
        return None
    stem = name[6:]
    if stem.endswith(".tmp.npz"):
        return None                                    # half-written checkpoint file (same exclusion as the settle glob)
    if not stem.endswith(".npz"):
        return None
    digits = stem[:-4]
    if not digits.isdigit():                            # digits only (06d-padded and unpadded bench names alike)
        return None
    return int(digits)


def scan_wave_chunks(run_dir: Path) -> tuple[list[tuple[int, Path]], list[str]]:
    """Scan <run_dir>/chunks/ -> ([(ci, path)] ascending by ci, problems). Problems = out-of-range
    ids / duplicates / leftover .tmp.npz; corruption is not detected here (it surfaces on read, see load_chunk_checked)."""
    problems: list[str] = []
    out: dict[int, Path] = {}
    try:
        d = chunks_dir_of(run_dir)
    except ChunkError as e:
        return [], [str(e)]
    if d is None:
        return [], [f"{run_dir}: no chunks/ directory"]
    for f in sorted(d.iterdir()):
        ci = parse_chunk_index(f.name)
        if ci is None:
            if f.name.endswith(".tmp.npz"):
                problems.append(f"{f.name}: leftover partial file (write interrupted)")   # not a product
            elif f.name.startswith("chunk_"):
                problems.append(f"{f.name}: unparseable chunk index")
            continue
        if ci in out:
            problems.append(f"chunk_{ci}: duplicate (padded and unpadded names coexisting?)")
            continue
        out[ci] = f
    return sorted(out.items()), problems


def chunks_dir_of(run_dir: Path) -> Path | None:
    """Directory holding the complete chunks: <run_dir>/chunks/; otherwise the bench-private <run_dir>/*/chunks/ (only one allowed);
    otherwise chunk_*.npz directly in the wave's private directory (--store full; the subdirectory name is not fixed - both are accepted)."""
    run_dir = Path(run_dir)
    d = run_dir / "chunks"
    if d.is_dir():
        return d
    if not run_dir.is_dir():
        return None
    hits = sorted(q for q in run_dir.glob("*/chunks") if q.is_dir())
    if len(hits) > 1:
        raise ChunkError(f"{run_dir}: {len(hits)} private chunks/ directories; one wave one directory, refusing to guess")
    if hits:
        return hits[0]
    flat = sorted({q.parent for q in run_dir.glob("*/chunk_*.npz")})
    if len(flat) > 1:
        raise ChunkError(f"{run_dir}: chunks scattered over {len(flat)} private directories, refusing to guess")
    return flat[0] if flat else None


def expected_n_chunks(shots: int, chunk: int) -> int:
    """n_chunks = ceil(shots / chunk) (bench plan is always [0, n_total); settle uses the same formula)."""
    return -(-int(shots) // int(chunk))


def refuse_fresh_overwrite(prod_chunks: Path, resume: bool = False) -> None:
    """With --production-out and no --resume, existing chunk products in the target chunks/ are rejected.
    A bench that set prod_chunk_base = 1 + max(on-disk id) regardless of --resume would APPEND a fresh rerun
    after the existing products while keeping them -> double counting of the same wave that a completeness check
    would not see. The proper rerun path is a new directory with a new seed; --resume is for interrupted runs
    only. This helper only refuses a fresh run colliding with a non-empty directory; it never rewrites storage paths."""
    if resume:
        return
    d = Path(prod_chunks)
    existing = [f for f in d.glob("chunk_*.npz")
                if f.name[6:-4].isdigit()]                # .tmp partial names have a non-digit middle, naturally excluded
    if existing:
        raise ChunkError(
            f"{d}: {len(existing)} chunk products already present (e.g. {existing[0].name}) without --resume:"
            "a fresh rerun would append at max+1 and keep the existing files -> same-wave double counting;"
            "rerun in a new directory with a new seed; --resume is only for interrupted runs")


# =====================================================================================
# Chunk loading and validation (route2_magna.CHUNK_FIELDS semantics; the five invariants mirror write_summary_route2)
# =====================================================================================
def load_chunk_checked(path: Path, params: dict, num_rings: int) -> tuple[dict, int]:
    """Load one production chunk and run every structural/invariant check settle requires.

    Returns (arrays, n_shots). Violations/corruption raise ChunkError (rollup/hieragg both account for these as corrupt chunks).
    params comes from the manifest params section (of shots/chunk/min_layer only min_layer is used)."""
    bootstrap_switching()                               # import root for run.route2_magna
    try:
        with np.load(path) as z:
            arr = {k: z[k] for k in z.files}
    except Exception as e:                              # noqa: BLE001(BadZipFile/EOFError/…)
        raise ChunkError(f"{path.name}: unreadable ({type(e).__name__}: {e})") from e
    from run.route2_magna import CHUNK_FIELDS           # noqa: PLC0415 (lazy import; no heavy deps at module top level)
    if set(arr) != set(CHUNK_FIELDS):
        raise ChunkError(f"{path.name}: fields {sorted(arr)} != production format {sorted(CHUNK_FIELDS)}")
    n = arr["first_layer"].shape[0]
    if n == 0 or n > int(params["chunk"]):
        raise ChunkError(f"{path.name}: row count {n} not in [1, {params['chunk']}]")
    na = int(arr["accepted"].sum())
    if arr["acc_dets_packed"].shape[0] != na:
        raise ChunkError(f"{path.name}: acc_dets_packed rows {arr['acc_dets_packed'].shape[0]} != accepted count {na}")
    for k, a in arr.items():
        if k != "acc_dets_packed" and a.shape[0] != n:
            raise ChunkError(f"{path.name}: field {k} rows {a.shape[0]} != {n}")
    # ---- the four pre-checks of settle.write_summary_route2 (verbatim semantics) ----
    acc = arr["accepted"].astype(bool)
    if not np.array_equal(acc, arr["first_layer"] > int(params["min_layer"])):
        raise ChunkError(f"{path.name}: accepted disagrees with first_layer > min_layer")
    if not np.all(arr["weight"] == 1.0):
        raise ChunkError(f"{path.name}: weight must always be 1")
    if np.any(arr["fail_prob"][~acc] != 0):
        raise ChunkError(f"{path.name}: fail_prob of a rejected shot is nonzero")
    rings = np.asarray(arr["fail_prob_rings"], dtype=np.float64)
    if rings.shape != (n, num_rings):
        raise ChunkError(f"{path.name}: fail_prob_rings shape {rings.shape} != ({n}, {num_rings})")
    if np.any(rings[~acc] != 0) or np.any((rings < 0) | (rings > 1)):
        raise ChunkError(f"{path.name}: fail_prob_rings must lie in [0,1] and be 0 for rejected shots")
    f = arr["fail_prob"].astype(np.float64)
    tol = 1e-12
    if np.any(f < rings.max(axis=1) - tol) or np.any(f > rings.sum(axis=1) + tol):
        raise ChunkError(f"{path.name}: block-level fail_prob incompatible with the per-ring values")
    return arr, n


class ChunkError(RuntimeError):
    """A production chunk is corrupt/contract-violating (rollup and hieragg both map this to the recompute list)."""


def same_chunk_content(a: dict, b: dict) -> bool:
    """Two chunk arrays are bitwise identical (dtype/shape/bytes compared; the timing fields relay_cpu_s/soft_cpu_s are not -
    run_formal.same_chunk + route2_magna.NONDETERMINISTIC_FIELDS semantics: same-seed reruns are not bitwise identical)."""
    bootstrap_switching()
    from run.route2_magna import NONDETERMINISTIC_FIELDS  # noqa: PLC0415
    if set(a) != set(b):
        return False
    return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()
               for k in a if k not in NONDETERMINISTIC_FIELDS)


# =====================================================================================
# Manifest identity: two layers (the A-layer algorithmic identity decides mergeability; B-layer build fingerprints are records only)
# =====================================================================================
#: Model keys read back from manifest.params for A-layer comparison (the env-resolving variants of
#: relay_iter_cap/relay_msg_enc/ge_resident/rs_graphs/osd_tie_dev/shotpar/bp_msg_enc/gamma_seed
#: were dropped - the pure version has no algorithm env, so H2 vanishes at the source; so_sha256 moved to the B layer).
MODEL_PARAM_KEYS = tuple(CC.MANIFEST_MODEL_KEYS)


def read_identity(man: dict, run_dir: Path | None = None) -> dict:
    """Read back both identity layers of a product directory -> {"algo": A-layer dict or None, "builds": {build_sha: {...}}}.

    Sources (when several exist they must agree, else ChunkError):
    - manifest["identity"]["algo"]: the full A layer recorded in a rollup merge directory;
    - "algo" in <run_dir>/identity.json: the full A layer recorded next to a production wave
      (includes the seed-domain fields);
    - manifest["identity"]["algo_core"]: the seed-independent core computed by the bench process itself,
      whose core_sha must equal the core_sha of the first two when they exist (runtime read-back check).
    A wave written by the bench alone carries only algo_core; "algo" is then None and the merge tools
    compare the cores (see manifest_identity / identity_diffs).
    B layer: manifest["identity"]["build"/"builds"] and the identity.json "build" all go into builds (deduplicated by sha)."""
    from . import identity as _ident                     # noqa: PLC0415
    mi = man.get("identity") or {}
    side = _ident.read_sidecar(run_dir) if run_dir is not None else None
    algo = mi.get("algo")
    if side is not None and side.get("algo") is not None:
        if algo is not None and algo.get("algo_sha") != side["algo"].get("algo_sha"):
            raise ChunkError(f"{run_dir}: manifest.identity.algo disagrees with the identity.json algo_sha")
        algo = algo or side["algo"]
    core = mi.get("algo_core")
    if core is not None and algo is not None and core.get("core_sha") != algo.get("core_sha"):
        raise ChunkError(f"{run_dir}: bench read-back core_sha {core.get('core_sha')} != recorded "
                         f"{algo.get('core_sha')} (the package/constants actually run differ from what was registered)")
    builds: dict = {}

    def _add(fp, src):
        if not fp:
            return
        k = _ident.build_sha(fp)
        e = builds.setdefault(k, {"fingerprint": fp, "sources": []})
        if src not in e["sources"]:
            e["sources"].append(src)

    label = str(run_dir) if run_dir is not None else "manifest"
    _add(mi.get("build"), label)
    if side is not None:
        _add(side.get("build"), label)
    for k, e in (mi.get("builds") or {}).items():
        dst = builds.setdefault(k, {"fingerprint": e["fingerprint"], "sources": []})
        for s_ in e.get("sources", []):
            if s_ not in dst["sources"]:
                dst["sources"].append(s_)
    return {"algo": algo, "builds": builds}


def manifest_identity(man: dict, run_dir: Path | None = None) -> dict:
    """A-layer comparison material: {"algo": the recorded A layer, "model": {params model keys, the whole circuit section}}.
    model is the read-back value bench wrote into the manifest; it belongs to the A layer as well (circuit parameters/circuit info).
    When no full A layer is recorded (a wave written by the bench alone), the bench's own
    manifest.identity.algo_core is returned under "core" and becomes the merge identity."""
    ident = read_identity(man, run_dir)
    p = {k: man.get("params", {}).get(k) for k in MODEL_PARAM_KEYS}
    out = {"algo": ident["algo"], "model": {"params": p, "circuit": man.get("circuit")}}
    if ident["algo"] is None:
        out["core"] = (man.get("identity") or {}).get("algo_core")
    return out


def identity_problems(ident: dict) -> list[str]:
    """Why a manifest identity cannot enter a merge (empty = usable). A full A layer is used as is;
    otherwise the bench-recorded core must exist and its core_sha must match its components."""
    from . import identity as _ident                     # noqa: PLC0415
    if ident.get("algo") is not None:
        return []
    core = ident.get("core")
    if core is None:
        return ["no algorithm identity record (manifest.identity.algo_core written by the bench, "
                "or a full A layer in identity.json / manifest.identity.algo)"]
    if not _ident.core_sha_ok(core):
        return ["manifest.identity.algo_core is inconsistent (core_sha does not match the recorded components)"]
    return []


def merged_identity_record(ident: dict, builds: dict) -> dict:
    """manifest["identity"] of a merge directory: the full A layer when recorded, else the shared core."""
    if ident.get("algo") is not None:
        return {"algo": ident["algo"], "builds": builds}
    return {"algo": None, "algo_core": ident.get("core"), "builds": builds}


def bench_result_problems(run_dir: Path, shots: int) -> list[str]:
    """Completion check of a wave without a completion marker: the bench result file
    (<run_dir>/_work/result.npz, written just before the wave file) must exist, report
    pass = true and cover the planned shots. Empty = complete."""
    p = locate_in_run(run_dir, "result.npz")
    if p is None:
        return [f"no {CC.WAVE_COMPLETE_MARKER} marker and no bench result file (_work/result.npz); "
                "the wave is not known to be complete"]
    try:
        with np.load(p, allow_pickle=False) as z:
            res = json.loads(str(z["__result__"]))
    except Exception as e:                               # noqa: BLE001
        return [f"{p.name}: bench result unreadable ({type(e).__name__}: {e})"]
    out = []
    if res.get("pass") is not True:
        out.append(f"{p.name}: the bench reported pass = {res.get('pass')!r} (a gate failed); the wave cannot be merged")
    if res.get("n_total") != int(shots):
        out.append(f"{p.name}: bench n_total {res.get('n_total')!r} != manifest shots {shots}")
    return out


def identity_diffs(ia: dict, ib: dict, la: str, lb: str) -> list[str]:
    """A-layer differences of two manifest identities (empty = mergeable). Only the A layer is compared; the B layer is not handled here.
    Two full A layers are compared as such; when either side carries only the bench core, the seed-independent
    cores are compared (the core of a full A layer is that layer minus its seed domain)."""
    from . import identity as _ident                     # noqa: PLC0415
    if ia.get("algo") is not None and ib.get("algo") is not None:
        algo = _ident.algo_diffs(ia.get("algo"), ib.get("algo"))
    else:
        algo = _ident.core_diffs(ia.get("core") or _ident.core_of(ia.get("algo")),
                                 ib.get("core") or _ident.core_of(ib.get("algo")))
    out = [f"{la} vs {lb}: {d}" for d in algo]
    pa, pb = (ia.get("model") or {}).get("params", {}), (ib.get("model") or {}).get("params", {})
    for k in sorted(set(pa) | set(pb)):
        if pa.get(k) != pb.get(k):
            out.append(f"{la} vs {lb}: params.{k} {pa.get(k)!r} ≠ {pb.get(k)!r}")
    ca, cb = (ia.get("model") or {}).get("circuit"), (ib.get("model") or {}).get("circuit")
    if ca != cb:
        ca, cb = ca or {}, cb or {}
        for k in sorted(set(ca) | set(cb)):
            if ca.get(k) != cb.get(k):
                out.append(f"{la} vs {lb}: circuit.{k} differs")
    return out


def manifest_identity_diffs(a: dict, b: dict, la: str, lb: str,
                            a_dir: Path | None = None, b_dir: Path | None = None) -> list[str]:
    """A-layer difference list of two manifests (empty = same algorithmic identity, mergeable)."""
    return identity_diffs(manifest_identity(a, a_dir), manifest_identity(b, b_dir), la, lb)


def merge_builds(*builds: dict) -> dict:
    """B-layer union ({build_sha: {"fingerprint", "sources"}})."""
    out: dict = {}
    for bd in builds:
        for k, e in (bd or {}).items():
            dst = out.setdefault(k, {"fingerprint": e["fingerprint"], "sources": []})
            for s_ in e.get("sources", []):
                if s_ not in dst["sources"]:
                    dst["sources"].append(s_)
    return out


def locate_in_run(run_dir: Path, name: str) -> Path | None:
    """Find name in a wave directory: first <run_dir>/name, then the bench-private <run_dir>/*/name (only one allowed)."""
    run_dir = Path(run_dir)
    p = run_dir / name
    if p.is_file():
        return p
    hits = sorted(q for q in run_dir.glob(f"*/{name}") if q.is_file()) if run_dir.is_dir() else []
    if len(hits) > 1:
        raise ChunkError(f"{run_dir}: {len(hits)} occurrences of {name} ({[str(h.relative_to(run_dir)) for h in hits]});"
                         "one wave one file, refusing to guess")
    return hits[0] if hits else None


def read_manifest(run_dir: Path) -> dict:
    p = locate_in_run(run_dir, "manifest.json")
    if p is None:
        raise ChunkError(f"{run_dir}: no manifest.json")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:                               # noqa: BLE001
        raise ChunkError(f"{run_dir}: manifest.json unreadable ({type(e).__name__}: {e})") from e


# =====================================================================================
# Wave file wave_reduced.npz: its self-check is half of the wave-completion criterion
# (the other half is the _COMPLETE marker of the archived production waves, or the bench's passing _work/result.npz)
# =====================================================================================
def chunk_digest_fn():
    """Chunk content digest function: the sole definition lives in
    route2production_gpu.seam.bench_store.chunk_digest; this is only a forwarding reference (lazy import).
    The np.savez zip header carries the write time, so a file-level md5 is not reproducible across runs; hence no md5 of the file."""
    from route2production_gpu.seam.bench_store import chunk_digest  # noqa: PLC0415
    return chunk_digest


def chunk_digest_list_sha(digests) -> str:
    """Total sha over the per-wave chunk_digest list (ascending chunk id): sha256("\n".join(digest hex)). manifest/
    the ledger/rollup all record this value (chunk_digest_sha)."""
    import hashlib                                     # noqa: PLC0415
    items = [m.decode("ascii") if isinstance(m, (bytes, np.bytes_)) else str(m) for m in digests]
    return hashlib.sha256("\n".join(items).encode("ascii")).hexdigest()


def hist_bins() -> int | None:
    """Histogram bin count (HIST_* constants live in config/driver.py, aggregated via defaults; None when absent)."""
    try:
        from route2production_gpu.config import defaults as _D     # noqa: PLC0415
        lo, hi, step = float(_D.HIST_LO), float(_D.HIST_HI), float(_D.HIST_STEP)
    except Exception:                                  # noqa: BLE001
        return None
    return int(round((hi - lo) / step)) + 2


def check_wave_reduced(path: Path, *, shots: int, chunk: int, min_layer: int) -> tuple[dict, list[str]]:
    """Wave-file self-check -> (info, problems). info = {n_shots, n_accepted, n_cap_hit, n_chunks, n_rows,
    chunk_digest (list), chunk_digest_sha}. Empty problems = self-check passed. Read-only, never writes.
    n_cap_hit (int64 scalar) = the total Relay cap-hit frozen shots of this wave; must satisfy 0 <= n_cap_hit <= n_accepted."""
    problems: list[str] = []
    info: dict = {}
    try:
        with np.load(path, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
    except Exception as e:                             # noqa: BLE001
        return info, [f"{path.name}: unreadable ({type(e).__name__}: {e})"]
    need = ("n_shots", "n_accepted", "n_cap_hit", "chunk_ids", "chunk_digest", "first_layer_hist",
            "hist_g_eff", "hist_g_eff_aug", "rows_chunk", "rows_index")
    miss = [k for k in need if k not in arr]
    bootstrap_switching()
    from run.route2_magna import CHUNK_FIELDS          # noqa: PLC0415
    miss += [f"rows_{f}" for f in CHUNK_FIELDS if f"rows_{f}" not in arr]
    if miss:
        return info, [f"{path.name}: missing fields {miss}"]
    want = expected_n_chunks(shots, chunk)
    ids = np.asarray(arr["chunk_ids"]).astype(np.int64).ravel()
    dg = [m.decode("ascii") if isinstance(m, bytes) else str(m) for m in np.asarray(arr["chunk_digest"]).ravel()]
    if ids.tolist() != list(range(want)):
            problems.append(f"{path.name}: incomplete chunk_ids (expected 0..{want - 1}, got {len(ids)})")
    if len(dg) != len(ids):
            problems.append(f"{path.name}: {len(dg)} chunk_digest entries != {len(ids)} chunks")
    if any(len(m) != 32 or any(c not in "0123456789abcdef" for c in m) for m in dg):
            problems.append(f"{path.name}: chunk_digest is not 32-char lowercase hex")
    n_shots, n_acc = int(np.asarray(arr["n_shots"])), int(np.asarray(arr["n_accepted"]))
    if n_shots != int(shots):
            problems.append(f"{path.name}: n_shots {n_shots} != planned {shots}")
    nch = np.asarray(arr["n_cap_hit"])
    n_cap = int(nch) if nch.shape == () and nch.dtype == np.int64 else None
    if n_cap is None:
            problems.append(f"{path.name}: n_cap_hit must be an int64 scalar (got dtype {nch.dtype} shape {nch.shape})")
    elif not 0 <= n_cap <= n_acc:
            problems.append(f"{path.name}: n_cap_hit {n_cap} out of range (must be 0..n_accepted {n_acc})")
    flh = np.asarray(arr["first_layer_hist"])
    if flh.ndim != 2 or flh.shape != (len(ids), CC.FIRST_LAYER_HIST_COLS):
            problems.append(f"{path.name}: first_layer_hist shape {flh.shape} != ({len(ids)}, {CC.FIRST_LAYER_HIST_COLS})")
    else:
        sizes = [min(int(chunk), int(shots) - int(ci) * int(chunk)) for ci in ids]
        if flh.sum(axis=1).astype(np.int64).tolist() != sizes:
            problems.append(f"{path.name}: first_layer_hist row sums disagree with the per-chunk row counts")
        if int(flh[:, int(min_layer) + 1:].sum()) != n_acc:
            problems.append(f"{path.name}: n_accepted {n_acc} != the count of first_layer > {min_layer}")
    nb = hist_bins()
    for k in ("hist_g_eff", "hist_g_eff_aug"):
        h = np.asarray(arr[k]).ravel()
        if nb is not None and h.size != nb:
            problems.append(f"{path.name}: {k} length {h.size} != {nb}")
        if int(h.sum()) != n_acc:
            problems.append(f"{path.name}: {k} counts sum to {int(h.sum())} != n_accepted {n_acc}")
    rc = np.asarray(arr["rows_chunk"]).ravel()
    nr = rc.size
    if any(np.asarray(arr[f"rows_{f}"]).shape[0] != nr for f in CHUNK_FIELDS) \
            or np.asarray(arr["rows_index"]).ravel().size != nr:
        problems.append(f"{path.name}: rows_* lengths disagree")
    elif nr and not set(rc.tolist()) <= set(ids.tolist()):
        problems.append(f"{path.name}: rows_chunk contains ids outside chunk_ids")
    info = {"n_shots": n_shots, "n_accepted": n_acc, "n_cap_hit": n_cap,
            "n_chunks": int(len(ids)), "n_rows": int(nr),
            "chunk_digest": dg, "chunk_digest_sha": chunk_digest_list_sha(dg)}
    return info, problems


# =====================================================================================
# Atomic writes (product discipline: tmp + os.replace; a failure never leaves a partial file)
# =====================================================================================
def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: dict) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=float) + "\n")


# =====================================================================================
# Comp2: double-double compensated sums (hierarchical float summation error -> zero at float64 granularity)
# =====================================================================================
@dataclass
class Comp2:
    """Neumaier/Kahan double-double accumulator. Invariant: |lo| <= ulp(hi)/2; the exact sum = hi+lo (as a real).
    Over n accumulations |error| <= sum_i |x_i| * (n*2^-106 + higher terms) - the perturbation of the float64 result stays below half an ulp
    (when n*2^-53 is far below the result magnitude, true for the 1e11 campaign): the hierarchical sum is the correctly rounded float64 of the exact sum."""
    hi: float = 0.0
    lo: float = 0.0

    def add(self, x: float) -> "Comp2":
        """TwoSum (Knuth) + final normalization: s and e are exact floating results, e = all rounding loss of this step
        (branch-free, no magnitude-order assumption); the real value of hi+lo is unchanged and the representation keeps |lo| <= u*|hi| (chain error by induction:
        each step <= 2u^2*(|a|+|x|), the classic Higham/Shewchuk double-double result)."""
        s = self.hi + x
        a2 = s - x
        b2 = s - a2
        e = (self.hi - a2) + (x - b2)
        lo = self.lo + e
        hi = s + lo                                   # TwoSum normalization (value unchanged)
        a2 = hi - lo
        b2 = hi - a2
        self.hi, self.lo = hi, (s - a2) + (lo - b2)
        return self

    def add2(self, x: "Comp2") -> "Comp2":
        self.add(x.hi)
        self.lo += x.lo
        return self

    def value(self) -> float:
        return self.hi + self.lo


def dd_add(ahi: np.ndarray, alo: np.ndarray, bhi: np.ndarray, blo: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray]:
    """double-double vector add (TwoSum + normalization): (ahi+alo)+(bhi+blo) -> (hi, lo),
    the |lo| <= u*|hi| invariant holds, so the chain error is <= 2D*u^2*sum by induction on depth D (independent of the term count).
    For the 1e11 campaign (D <= 24,414 waves) the relative deviation <= 6.1e-28 is far below 2^-53, half an ulp of float64,
    so the hierarchical final value is the correctly rounded float64 of the exact sum (outside measure-zero rounding-tie neighborhoods)."""
    s = ahi + bhi
    a2 = s - bhi
    b2 = s - a2
    err = (ahi - a2) + (bhi - b2)
    lo = alo + blo + err
    hi = s + lo                                       # TwoSum normalization (real value unchanged)
    a2 = hi - lo
    b2 = hi - a2
    return hi, (s - a2) + (lo - b2)


def cumsum_compensated(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """double-double prefix sums (Hillis tree scan, ceil(log2 n) dd_add rounds): -> (hi, lo).

    Each prefix combines at most ceil(log2 n) dd_add rounds (a normalized double-double add, per-step error <= 2u^2*(|a|+|b|));
    intermediate dd values stay <= sum|x|*(1+O(u)), so every prefix deviates from the exact sum by at most 2*ceil(log2 n)*u^2*sum|x|
    (only logarithmic in the term count; u = 2^-53). At n = 2e5 the bound is ~5e-31*sum|x|, twelve orders below the naive cumsum
    gamma_n ~ n*u. test_proof.py machine-checks every prefix against 8x this bound on adversarial data (sign cancellation,
    magnitudes spanning 1e14) using exact Fraction arithmetic.

    (A single-level Neumaier vectorization using cumsum + fast-two-sum residuals is not used: it is inexact under large
    magnitude-order reversals; the tree dd scan has a provable bound.)"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return x.copy(), np.zeros(0)
    hi = x.copy()
    lo = np.zeros(n)
    stride = 1
    while stride < n:
        b_hi, b_lo = hi[stride:], lo[stride:]
        a_hi, a_lo = hi[:-stride], lo[:-stride]
        hi[stride:], lo[stride:] = dd_add(a_hi, a_lo, b_hi, b_lo)
        stride <<= 1
    return hi, lo


# =====================================================================================
# Tau stepping table (the hierarchical counterpart of sweep_prob; merge = row-wise addition on the union grid)
# =====================================================================================
@dataclass
class TauTable:
    """One tau stepping table for a confidence level (conf in {g_eff, g_eff_aug}; taus deduplicated, descending, including a -inf row when present).

    Each row over {conf >= tau}: n_keep (int, exact), sum f / sum f^2 (f = fail_prob; Comp2 components),
    sum pr / sum pr^2 (pr = row mean of fail_prob_rings), and the per-ring column sums (nring Comp2 values).
    Built from one wave's accepted set; merge gives strictly identical values under any partition/order (additivity over set partitions)."""
    tau: np.ndarray                       # float64 descending (settle: c = conf.astype(f64), non-finite -> -inf)
    n_keep: np.ndarray                    # int64
    f1_hi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    f1_lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    f2_hi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    f2_lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pr1_hi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pr1_lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pr2_hi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pr2_lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ring_hi: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))   # (rows, nring)
    ring_lo: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    nring: int = 0

    @staticmethod
    def build(conf: np.ndarray, f: np.ndarray, pr: np.ndarray, rings: np.ndarray) -> "TauTable":
        """Built from the wave's accepted set. conf/f/pr are float64 (rings (n, nring) float64);
        sort/dedup/cumulate semantics mirror settle.sweep_prob verbatim (argsort(-c, stable) -> last-dedup -> descending),
        but the row values depend only on the set {conf >= tau} (order-independent; report identity 4)."""
        c = np.where(np.isfinite(conf), conf, -np.inf)
        if c.size == 0:                                  # empty accepted set (fully rejected wave): empty table (settle-style early exit)
            z = np.zeros(0)
            return TauTable(tau=z, n_keep=np.zeros(0, np.int64), f1_hi=z, f1_lo=z, f2_hi=z,
                            f2_lo=z, pr1_hi=z, pr1_lo=z, pr2_hi=z, pr2_lo=z,
                            ring_hi=np.zeros((0, rings.shape[1])),
                            ring_lo=np.zeros((0, rings.shape[1])), nring=rings.shape[1])
        order = np.argsort(-c, kind="stable")
        c, f, pr = c[order], np.asarray(f)[order], np.asarray(pr)[order]
        r = np.asarray(rings)[order]
        last = np.flatnonzero(np.r_[c[1:] != c[:-1], True])
        n_keep = (last + 1).astype(np.int64)
        s1h, s1l = cumsum_compensated(f)
        s2h, s2l = cumsum_compensated(f * f)
        p1h, p1l = cumsum_compensated(pr)
        p2h, p2l = cumsum_compensated(pr * pr)
        rh = np.zeros((len(last), r.shape[1]))
        rl = np.zeros_like(rh)
        for j in range(r.shape[1]):                     # compensated prefix sums per ring column (last row taken)
            ch, cl = cumsum_compensated(r[:, j])
            rh[:, j], rl[:, j] = ch[last], cl[last]
        return TauTable(tau=c[last], n_keep=n_keep,
                        f1_hi=s1h[last], f1_lo=s1l[last], f2_hi=s2h[last], f2_lo=s2l[last],
                        pr1_hi=p1h[last], pr1_lo=p1l[last], pr2_hi=p2h[last], pr2_lo=p2l[last],
                        ring_hi=rh, ring_lo=rl, nring=r.shape[1])

    @staticmethod
    def merge(tables: list["TauTable"]) -> "TauTable":
        """Row-wise addition on the union grid (identical under any partition/order). A list of empty tables -> one empty table (nring 0).

        Each union tau row takes the value sum_w of this table's row at the smallest tau' >= tau (0 when absent) -
        exactly the counts/sums of {conf >= tau} partitioned by wave (identities in the module header)."""
        import bisect                                   # noqa: PLC0415
        tables = [t for t in tables if len(np.asarray(t.tau))]
        if not tables:
            return TauTable(tau=np.zeros(0), n_keep=np.zeros(0, np.int64), nring=0)
        nring = tables[0].nring
        for t in tables:
            if t.nring != nring:
                raise ValueError(f"tau table ring counts disagree: {t.nring} vs {nring}")
        taus = np.unique(np.concatenate([np.asarray(t.tau) for t in tables]))[::-1]  # deduplicated, descending
        # Per-table ascending -tau keys (for bisect); row index p = position of the last tau' >= tau
        # (elements <= -tau form a prefix of the ascending -tau list; bisect_right - 1 takes that prefix's last element;
        #  tau comes from the union and each table's taus are exact float64, so a hit is an exact equality)
        negs = [(-np.asarray(t.tau)).tolist() for t in tables]
        n_keep = np.zeros(len(taus), np.int64)
        f1h = np.zeros(len(taus)); f1l = np.zeros(len(taus))
        f2h = np.zeros(len(taus)); f2l = np.zeros(len(taus))
        p1h = np.zeros(len(taus)); p1l = np.zeros(len(taus))
        p2h = np.zeros(len(taus)); p2l = np.zeros(len(taus))
        rh = np.zeros((len(taus), nring)); rl = np.zeros((len(taus), nring))
        for w, t in enumerate(tables):
            # Row index of this table at each union tau (the last tau' >= tau); -1 = no contribution
            ps = np.array([bisect.bisect_right(negs[w], -tv) - 1 for tv in taus], int)
            m = ps >= 0
            if not m.any():
                continue
            idx = ps[m]
            n_keep[m] += t.n_keep[idx]
            for hia, loa, hib, lob in ((f1h, f1l, t.f1_hi, t.f1_lo), (f2h, f2l, t.f2_hi, t.f2_lo),
                                       (p1h, p1l, t.pr1_hi, t.pr1_lo), (p2h, p2l, t.pr2_hi, t.pr2_lo)):
                hia[m], loa[m] = dd_add(hia[m], loa[m], hib[idx], lob[idx])
            rh[m], rl[m] = dd_add(rh[m], rl[m], t.ring_hi[idx], t.ring_lo[idx])
        return TauTable(tau=taus, n_keep=n_keep, f1_hi=f1h, f1_lo=f1l, f2_hi=f2h, f2_lo=f2l,
                        pr1_hi=p1h, pr1_lo=p1l, pr2_hi=p2h, pr2_lo=p2l, ring_hi=rh, ring_lo=rl,
                        nring=nring)

    def ascending(self) -> "TauTable":
        """Reordered ascending by tau (the same final state sweep_prob returns after argsort(taus))."""
        idx = np.argsort(np.asarray(self.tau))
        return TauTable(tau=np.asarray(self.tau)[idx], n_keep=np.asarray(self.n_keep)[idx],
                        f1_hi=self.f1_hi[idx], f1_lo=self.f1_lo[idx],
                        f2_hi=self.f2_hi[idx], f2_lo=self.f2_lo[idx],
                        pr1_hi=self.pr1_hi[idx], pr1_lo=self.pr1_lo[idx],
                        pr2_hi=self.pr2_hi[idx], pr2_lo=self.pr2_lo[idx],
                        ring_hi=self.ring_hi[idx], ring_lo=self.ring_lo[idx], nring=self.nring)


# =====================================================================================
# Exact merge quantiles (the hierarchical counterpart of nanpercentile: merging each run's sorted arrays = pooled order statistics)
# =====================================================================================
def _f32_order_key(x: np.ndarray) -> np.ndarray:
    """float32 bit pattern -> order-preserving uint32 key (negatives flipped; NaNs never enter - the caller filters them)."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    neg = (b >> np.uint64(31)).astype(bool)
    return np.where(neg, np.uint64(0xFFFFFFFF) - (b & np.uint64(0xFFFFFFFF)), b | np.uint64(0x80000000))


def _key_to_f32(k: np.uint64) -> np.float32:
    kk = int(k)
    if kk & 0x80000000:                                # key top bit 1 -> originally non-negative: b = key minus the sign bit
        b = kk & 0x7FFFFFFF
    else:                                              # key top bit 0 -> originally negative: b = full complement
        b = 0xFFFFFFFF - kk
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def pooled_count_leq(runs: list[np.ndarray], v: np.float32) -> int:
    """Pooled count of {x <= v} (runs = the per-run sorted float32 arrays)."""
    return int(sum(np.searchsorted(r, v, side="right") for r in runs))


def pooled_order_statistic(runs: list[np.ndarray], k: int) -> np.float32:
    """Pooled k-th smallest (0-based) - bisection on the value range (<=33 rounds, each O(runs*log)) lands exactly on a float32 bit pattern."""
    if k < 0 or k >= sum(len(r) for r in runs):
        raise IndexError(f"order-statistic index {k} out of range")
    lo, hi = np.uint64(0), np.uint64(0xFFFFFFFF)
    while lo < hi:
        mid = (lo + hi) // np.uint64(2)
        if pooled_count_leq(runs, _key_to_f32(mid)) >= k + 1:
            hi = mid
        else:
            lo = mid + np.uint64(1)
    return _key_to_f32(lo)


def pooled_nanpercentile_linear(runs: list[np.ndarray], q: float) -> float:
    """The pooled exact version of np.nanpercentile(x, q) (method='linear', float64 semantics).

    Reproduces the numpy formula bit-for-bit (numpy.lib._function_base_impl): virtual = (n-1)*(q/100),
    gamma = virtual - floor(virtual), _lerp = a + (b-a)*gamma, switching to b - (b-a)*(1-gamma) when gamma >= 0.5,
    where a/b are the pooled floor(virtual)-th/ceil(virtual)-th smallest (exact order statistics;
    values are float32 bit patterns -> lossless as float64)."""
    n = sum(len(r) for r in runs)
    if n == 0:
        return float("nan")
    virtual = (n - 1) * (q / 100.0)
    lo_i = int(np.floor(virtual))
    hi_i = min(lo_i + 1, n - 1)
    gamma = virtual - lo_i
    a = float(pooled_order_statistic(runs, lo_i))
    b = float(pooled_order_statistic(runs, hi_i))
    diff = b - a
    val = a + diff * gamma
    if gamma >= 0.5:
        val = b - diff * (1.0 - gamma)
    return val
