# -*- coding: utf-8 -*-
"""Acceptance-vs-error curves: hard-postselection window W x forced-gap threshold tau.

For each W: hard_keep = no detector fired in the first W layers (first_layer > W); soft keep
<=> hard_keep and G_eff >= tau.
  total retention = #keep / N (= hard-postselection retention x gap acceptance rate)
  conditional error rate = #fail(keep) / #keep, Wilson 95% interval
Failure conventions (per-shot residual resid = obs XOR Relay prediction, 4l bits, 12 at l=3):
  any      = any of the 4l observables mispredicted (primary convention; the paper's block error
             rate P_block, Appendix E 2)
  weighted = probability that the state of at least one ring fails, rings treated as independent
             (stim_weighted_failure; block-level weighted convention, for comparison; only an Xbar*X_R
             flip -> 1, a Zbar*Z_R flip -> 1/2)
  per_ring = failed rings per shot / nblk (unweighted per-state error rate, reported for comparison
             with per_ring_weighted): ring k fails when either of its two correlated quantities Xbar*X_R (bit x_k)
             or Zbar*Z_R (bit z_k) flips; the unweighted per-state error rate = the mean of per_ring over
             kept shots (= expected failed rings / 2l). **Thresholds and operating points are still
             chosen by `any`**: summarize's per_ring sections read the per-state error rate at the
             operating point selected on the any curve (same tau); no separate threshold sweep.
             The default bit layout ring_pairs is [(k, k + nblk)] - the route-1 stim circuit writes
             its observable block as nblk Xbar_ring*X_ref entries in ring order followed by nblk
             Zbar_ring*Z_ref entries in the same ring order (nblk = 2l: 6 on BC(3,7));
             observable_ring_layout(circuit) re-checks this layout from the circuit's
             OBSERVABLE_INCLUDE -> MPP product supports. The route-2 circuits read out a different
             frame (switching/README.md, route 2 readout frames), which observable_ring_layout rejects:
             route 2 Y passes its ring_pairs explicitly (switching/run/route2_stim.py), route 2 T
             settles from magna's per-shot failure probabilities.
  per_ring_weighted = per-shot sum of ring weights w_ring / nblk; its mean over kept shots is the
             paper's per-state infidelity 1-F (Appendix E 2):
             w_ring uses the same single-block weight formula as `weighted` - only Xbar*X_R flipped
             (residual Zbar, |<T|Z|T>|^2 = 0) -> 1; only Zbar*Z_R flipped (residual Xbar) -> 1/2;
             both flipped (residual Ybar) -> 1/2 (|<T|X|T>|^2 = |<T|Y|T>|^2 = 1/2); linear average
             across blocks, not 1 - prod(1 - w). Operating point likewise chosen by `any`.
W >= R+1 (pure hard postselection) needs no decoding: all kept samples have the zero syndrome and
the raw observables are used directly (cross-checked against the decoded result).
"""
from __future__ import annotations

import numpy as np

Z95 = 1.959963984540054
NO_DETECTION = 255          # first_layer sentinel: no detector fired in this shot
#: per-state metrics: summarize emits one section for each after any/weighted; operating points are
#: chosen on the any curve
PER_STATE_METRICS = ("per_ring", "per_ring_weighted")


def wilson_interval(errors: float, n: int, z: float = Z95):
    """Wilson score interval (same formula as the reference statistics module; `errors` may be a
    weighted count)."""
    if n == 0:
        return (0.0, 1.0)
    phat = errors / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * (phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5
    lo = 0.0 if errors == 0 else max(0.0, (center - margin) / denom)
    return (lo, min(1.0, (center + margin) / denom))


def first_detection_layer(dets: np.ndarray, detector_layer: np.ndarray) -> np.ndarray:
    """Layer (1..R+1) of each shot's earliest firing detector; no firing = NO_DETECTION."""
    dets = np.asarray(dets, dtype=bool)
    layers = np.asarray(detector_layer)
    out = np.full(dets.shape[0], NO_DETECTION, dtype=np.uint8)
    for L in sorted(np.unique(layers), reverse=True):
        hit = dets[:, layers == L].any(axis=1)
        out[hit] = L
    return out


def resid_bits(obs: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(n, k <= 16) flips -> uint16 bit mask (bit j = observable j)."""
    r = np.asarray(obs, dtype=np.uint16) ^ np.asarray(pred, dtype=np.uint16)
    return (r << np.arange(r.shape[1], dtype=np.uint16)).sum(axis=1).astype(np.uint16)


def unpack_bits(mask: np.ndarray, k: int) -> np.ndarray:
    return ((np.asarray(mask, dtype=np.uint16)[:, None] >> np.arange(k, dtype=np.uint16)) & 1).astype(np.uint8)


def default_ring_pairs(k: int = 12) -> list[tuple[int, int]]:
    """Default bit layout: ring r's (Xbar*X_R bit, Zbar*Z_R bit) = (r, r + k/2) (both route circuits
    lay their observables out this way; see the module docstring)."""
    nblk = k // 2
    return [(r, r + nblk) for r in range(nblk)]


def _state_weight(ox: np.ndarray, oz: np.ndarray, state: str) -> np.ndarray:
    """Single-ring failure weight: T (default) only Xbar*X_R flipped -> 1, Zbar*Z_R flipped -> 1/2;
    Y: Xbar*X_R XOR Zbar*Z_R (Xbar, Zbar -> 1, Ybar -> 0)."""
    if state == "T":
        return np.where(ox & ~oz, 1.0, np.where(oz, 0.5, 0.0))
    if state == "Y":
        return (ox ^ oz).astype(np.float64)
    raise ValueError(f"state must be one of {tuple(RING_CLASS_WEIGHTS)}")


def failure_metrics(resid_mask: np.ndarray, k: int = 12, ring_pairs=None, state: str = "T") -> dict:
    """Residual bit mask -> arrays {'any': bool, 'weighted': float, 'per_ring': float,
    'per_ring_weighted': float}.

    any / weighted are bitwise unchanged from the original convention; per_ring = failed rings /
    ring count; per_ring_weighted = sum of single-ring T-failure weights / ring count
    (ring_pairs defaults to default_ring_pairs(k) = [(Xbar*X_R bit, Zbar*Z_R bit)]).
    state selects the weight table RING_CLASS_WEIGHTS[state]; the default "T" is bitwise unchanged,
    "Y" gives per-ring w = Xbar*X_R XOR Zbar*Z_R. any / per_ring do not depend on state (any single
    bit flip counts).
    """
    bits = unpack_bits(resid_mask, k)
    nblk = k // 2
    ox, oz = bits[:, :nblk].astype(bool), bits[:, nblk:].astype(bool)
    w = _state_weight(ox, oz, state)       # = the stim_weighted_failure definition
    pairs = np.asarray(default_ring_pairs(k) if ring_pairs is None else ring_pairs, dtype=int).reshape(-1, 2)
    rx, rz = bits[:, pairs[:, 0]].astype(bool), bits[:, pairs[:, 1]].astype(bool)
    w_ring = _state_weight(rx, rz, state)     # single-ring failure weight (same formula as one weighted block)
    return {"any": bits.any(axis=1), "weighted": 1.0 - np.prod(1.0 - w, axis=1),
            "per_ring": (rx | rz).sum(axis=1) / float(len(pairs)),
            "per_ring_weighted": w_ring.sum(axis=1) / float(len(pairs))}


def observable_ring_layout(circuit) -> list[tuple[int, int]]:
    """Verify the observable bit layout from the stim circuit definition: returns each ring's
    (Xbar*X_R bit, Zbar*Z_R bit), ordered by ascending X bit.

    Parsing: OBSERVABLE_INCLUDE(i) rec[-m] -> the (current-measurement-count - m)-th measurement ->
    must be a pure-X or pure-Z MPP product; the Xbar_ring*X_ref and Zbar_ring*Z_ref of the same ring
    have identical supports (ring data qubits + reference qubit), so grouping by support yields the
    rings. Anything not matching this structure (multiple recs, mixed Paulis, a group without exactly
    one X and one Z) raises ValueError - no silent guessing.
    """
    import stim

    meas: list[tuple[str | None, frozenset]] = []
    obs_rec: dict[int, list[int]] = {}
    for inst in circuit.flattened():
        name = inst.name
        if name == "OBSERVABLE_INCLUDE":
            i = int(inst.gate_args_copy()[0])
            obs_rec.setdefault(i, []).extend(len(meas) + t.value for t in inst.targets_copy()
                                             if t.is_measurement_record_target)
            continue
        if not stim.gate_data(name).produces_measurements:
            continue
        for grp in inst.target_groups():
            if name == "MPP":
                kinds = {"X" if t.is_x_target else "Z" if t.is_z_target else "Y" if t.is_y_target else "?"
                         for t in grp}
                meas.append((kinds.pop() if len(kinds) == 1 else None, frozenset(t.value for t in grp)))
            else:
                meas.append((None, frozenset(t.value for t in grp)))
    groups: dict[frozenset, dict[str, int]] = {}
    for i in sorted(obs_rec):
        recs = obs_rec[i]
        if len(recs) != 1:
            raise ValueError(f"observable {i} has {len(recs)} recs (expected 1 MPP product)")
        basis, support = meas[recs[0]]
        if basis not in ("X", "Z"):
            raise ValueError(f"observable {i} is not a pure X or Z MPP product")
        g = groups.setdefault(support, {})
        if basis in g:
            raise ValueError(f"observable {i} shares support and basis with {g[basis]}")
        g[basis] = i
    pairs = []
    for g in groups.values():
        if set(g) != {"X", "Z"}:
            raise ValueError(f"ring group {g} is not one X plus one Z")
        pairs.append((g["X"], g["Z"]))
    return sorted(pairs)


def sweep(n_total: int, keep_hard: np.ndarray, conf: np.ndarray, fail: np.ndarray) -> dict:
    """Full threshold sweep for one W (thresholds = every confidence value that occurs).

    Returns dict(tau, n_keep, retention, err, err_lo, err_hi), ascending by tau (descending
    retention). An empty hard-postselection set (possible for tiny batches at some windows) yields an
    all-empty curve - max_retention_at is then always None and write_summary skips persisting it
    (this used to IndexError on cum_f[last]; output for batches with non-empty windows is unchanged
    byte for byte).
    """
    c = np.asarray(conf, dtype=np.float64)[keep_hard]
    f = np.asarray(fail, dtype=np.float64)[keep_hard]
    if c.size == 0:
        empty = np.array([])
        return {"tau": empty, "n_keep": np.array([], int), "retention": empty, "fail_count": empty,
                "err": empty, "err_lo": empty, "err_hi": empty}
    c = np.where(np.isfinite(c), c, -np.inf)
    order = np.argsort(-c, kind="stable")
    c, f = c[order], f[order]
    cum_f = np.cumsum(f)
    # threshold tau = every distinct value; keep <=> conf >= tau -> take the last position of each value
    last = np.flatnonzero(np.r_[c[1:] != c[:-1], True])
    n_keep = last + 1
    errs = cum_f[last]
    taus = c[last]
    lo_hi = np.array([wilson_interval(e, n) for e, n in zip(errs, n_keep)]) if len(last) else np.zeros((0, 2))
    idx = np.argsort(taus)
    return {"tau": taus[idx], "n_keep": n_keep[idx], "retention": n_keep[idx] / n_total,
            "fail_count": errs[idx], "err": errs[idx] / n_keep[idx],
            "err_lo": lo_hi[idx, 0] if len(last) else lo_hi[:, 0],
            "err_hi": lo_hi[idx, 1] if len(last) else lo_hi[:, 1]}


def max_retention_at(curve: dict, target: float, *, conservative: bool = False, min_fail: int = 0) -> dict | None:
    """Maximum total retention with conditional error rate <= target (conservative=True uses the
    Wilson upper bound) and its operating point."""
    j = _select_index(curve, target, conservative=conservative, min_fail=min_fail)
    if j is None:
        return None
    return {k: (float(v[j]) if np.ndim(v) else v) for k, v in curve.items()}


def _select_index(curve: dict, target: float, *, conservative: bool = False, min_fail: int = 0) -> int | None:
    """Point-selection rule of max_retention_at (returns a curve index; None when no point qualifies)."""
    err = curve["err_hi"] if conservative else curve["err"]
    ok = (err <= target) & (curve["fail_count"] >= min_fail)
    if not ok.any():
        return None
    return int(np.flatnonzero(ok)[np.argmax(curve["retention"][ok])])


def sorted_cumsum(keep_hard: np.ndarray, conf: np.ndarray, fail: np.ndarray) -> np.ndarray:
    """Cumulative sum of fail under sweep's own ordering (confidence descending, stable, non-finite
    -> -inf); position n_keep-1 = the count at that operating point."""
    c = np.asarray(conf, dtype=np.float64)[keep_hard]
    f = np.asarray(fail, dtype=np.float64)[keep_hard]
    c = np.where(np.isfinite(c), c, -np.inf)
    return np.cumsum(f[np.argsort(-c, kind="stable")])


def wilson_interval_vec(errors: np.ndarray, n: np.ndarray, z: float = Z95) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised wilson_interval (for the per-state curves; the any/weighted curves keep the original
    scalar version so their output is bitwise unchanged)."""
    e = np.asarray(errors, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    phat = e / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    lo = np.where(e == 0, 0.0, np.maximum(0.0, (center - margin) / denom))
    return lo, np.minimum(1.0, (center + margin) / denom)


def per_state_curve(curve_any: dict, cum: np.ndarray) -> dict:
    """A full per-state-metric curve on the tau grid of the any curve (per tau: fail_count = sum of
    per-state values, err = /n_keep, Wilson approximation)."""
    nk = np.asarray(curve_any["n_keep"])
    if nk.size == 0:
        return {k: np.asarray(v) for k, v in curve_any.items()}
    fc = cum[nk - 1]
    lo, hi = wilson_interval_vec(fc, nk)
    return {"tau": curve_any["tau"], "n_keep": nk, "retention": curve_any["retention"],
            "fail_count": fc, "err": fc / nk, "err_lo": lo, "err_hi": hi}


def per_ring_at(curve_any: dict, cum: np.ndarray, target: float, *, conservative: bool = False) -> dict | None:
    """Operating point chosen on the any curve (same rule as max_retention_at); the per-state value is
    read at that same tau (same kept set).

    cum = sorted_cumsum(same hard-postselection set, same confidence, per-shot per-state values).
    Returns {tau, n_keep, retention, fail_count (= sum of per-state values), err, err_lo, err_hi,
    any_err, any_fail_count}; the Wilson interval treats the sum of per-state values as a weighted
    count and n_keep as the trial count (same approach as the weighted convention; correlations
    between rings are not accounted for - an approximation).
    """
    j = _select_index(curve_any, target, conservative=conservative)
    if j is None:
        return None
    nk = int(curve_any["n_keep"][j])
    e = float(cum[nk - 1])
    lo, hi = wilson_interval(e, nk)
    return {"tau": float(curve_any["tau"][j]), "n_keep": float(nk), "retention": float(curve_any["retention"][j]),
            "fail_count": e, "err": e / nk, "err_lo": lo, "err_hi": hi,
            "any_err": float(curve_any["err"][j]), "any_fail_count": float(curve_any["fail_count"][j])}


# =====================================================================================
# Per-ring three-class counts and uniformity test: are the 2l rings' marginal error rates equal?
# =====================================================================================
#: ring residual class codes: 0 = no error; 1 = Xbar (only Zbar*Z_R flipped); 2 = Ybar (both flipped);
#: 3 = Zbar (only Xbar*X_R flipped)
RING_CLASSES = ("X", "Y", "Z")
#: single-ring T-state failure weight per class (from |<T|P|T>|^2: Zbar -> 1, Xbar/Ybar -> 1/2; the
#: same formula as one weighted block)
RING_CLASS_WEIGHT = {"X": 0.5, "Y": 0.5, "Z": 1.0}
#: class descriptions as they appear in persisted summaries (data strings: exact values are part of
#: the output contract, kept verbatim)
RING_CLASS_DOC = {"X": "only ZbarZ_R flips = residual Xbar (T failure weight 1/2)",
                  "Y": "XbarX_R and ZbarZ_R both flip = residual Ybar (weight 1/2)",
                  "Z": "only XbarX_R flips = residual Zbar (weight 1)"}
#: |Y> version: a Ybar residual is trivial for |Y>; Xbar and Zbar both fail (1 - F)
RING_CLASS_WEIGHT_Y = {"X": 1.0, "Y": 0.0, "Z": 1.0}
RING_CLASS_DOC_Y = {"X": "only ZbarZ_R flips = residual Xbar (Y failure weight 1)",
                    "Y": "XbarX_R and ZbarZ_R both flip = residual Ybar (trivial for |Y>; weight 0)",
                    "Z": "only XbarX_R flips = residual Zbar (weight 1)"}
#: target state -> weight table / description (default T)
RING_CLASS_WEIGHTS = {"T": RING_CLASS_WEIGHT, "Y": RING_CLASS_WEIGHT_Y}
RING_CLASS_DOCS = {"T": RING_CLASS_DOC, "Y": RING_CLASS_DOC_Y}


def default_ring_labels(nring: int = 6) -> list[str]:
    """Default ring labels: ring r = the r-th of the code's rings() = (beta, i) = (r // l, r % l) with
    l = nring/2 (the circuits write their observable block in rings() order; re-checked against the
    MPP supports in tests)."""
    l = nring // 2
    return [f"beta{r // l}_i{r % l}" for r in range(nring)]


def ring_class_codes(resid_mask: np.ndarray, k: int = 12, ring_pairs=None) -> np.ndarray:
    """Residual bit mask -> (n, nring) uint8 class codes (see RING_CLASSES; 0 = ring error-free)."""
    bits = unpack_bits(resid_mask, k)
    pairs = np.asarray(default_ring_pairs(k) if ring_pairs is None else ring_pairs, dtype=int).reshape(-1, 2)
    x, z = bits[:, pairs[:, 0]].astype(bool), bits[:, pairs[:, 1]].astype(bool)
    return np.where(z & ~x, 1, np.where(x & z, 2, np.where(x, 3, 0))).astype(np.uint8)


def ring_events(keep_hard: np.ndarray, conf: np.ndarray, codes: np.ndarray) -> tuple:
    """Ring error events inside the hard-postselection set, listed under sweep's own ordering
    (confidence descending, stable, non-finite -> -inf): (rows, cols, vals, nring) - rows = sorted
    positions, cols = ring indices, vals = class codes. Keeping the first n_keep positions of a
    working point <=> events with rows < n_keep (identical kept sets as sweep's). Errors are rare, so
    the event table is tiny."""
    c = np.asarray(conf, dtype=np.float64)[keep_hard]
    c = np.where(np.isfinite(c), c, -np.inf)
    order = np.argsort(-c, kind="stable")
    cs = np.asarray(codes)[keep_hard][order]
    rows, cols = np.nonzero(cs)
    return rows, cols, cs[rows, cols], cs.shape[1]


def ring_counts_top(events: tuple, n_keep: int) -> np.ndarray:
    """Per-ring three-class counts of the first n_keep sorted shots, shape (3, nring), row order =
    RING_CLASSES (X, Y, Z)."""
    rows, cols, vals, nring = events
    m = rows < n_keep
    out = np.zeros((3, nring), np.int64)
    np.add.at(out, (vals[m].astype(int) - 1, cols[m]), 1)
    return out


def ring_uniformity_test(counts: np.ndarray, n_keep: int, *, weighted: bool, labels=None,
                         n_sim: int = 20000, seed: int = 0, state: str = "T") -> dict:
    """Are the 2l rings' per-ring failure rates uniform (H0: equal marginal error rates per ring)?

    counts: (3, nring) three-class counts (row order X, Y, Z). Per-ring value v_r = sum_c w_c*n_{c,r}
    with w = 1 (weighted=False) or RING_CLASS_WEIGHT (weighted=True). Statistic
    S = sum_r (v_r - v_mean)^2 / v_mean (v_mean = mean; i.e. Pearson chi^2). p value
    (method="monte_carlo"): conditioned on the class totals, H0 distributes each class's events as an
    independent uniform multinomial over the rings; n_sim simulations give P(S_sim >= S_obs) (with the
    +1 correction); valid for small counts and half-integer weights alike. The asymptotic
    chi^2(nring-1) p value p_chi2 is also reported (trustworthy only unweighted with expected count
    >= 5 per ring; for reference). max/min: point estimates of the per-ring rates v_r / n_keep with
    Wilson 95% intervals (with weights, v_r is treated as a weighted count - an approximation).
    """
    from scipy.stats import chi2

    counts = np.asarray(counts, dtype=np.int64)
    nring = counts.shape[1]
    labels = default_ring_labels(nring) if labels is None else list(labels)
    w = np.array([RING_CLASS_WEIGHTS[state][c] for c in RING_CLASSES]) if weighted else np.ones(3)
    v = (w[:, None] * counts).sum(axis=0)
    total = float(v.sum())

    def stat(vals):
        mean = vals.sum(axis=-1, keepdims=True) / nring
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(mean > 0, ((vals - mean) ** 2 / np.where(mean > 0, mean, 1.0)).sum(axis=-1, keepdims=True), 0.0)
        return q[..., 0]

    s_obs = float(stat(v[None, :])[0])
    if total == 0:
        p_mc, p_asym = 1.0, 1.0
    else:
        rng = np.random.default_rng(seed)
        sim = np.zeros((n_sim, nring))
        for ci in range(3):
            tot = int(counts[ci].sum())
            if tot:
                sim += w[ci] * rng.multinomial(tot, np.full(nring, 1.0 / nring), size=n_sim)
        p_mc = float((1 + np.sum(stat(sim) >= s_obs - 1e-12)) / (n_sim + 1))
        p_asym = float(chi2.sf(s_obs, nring - 1))

    def ext(j):
        lo, hi = wilson_interval(float(v[j]), int(n_keep))
        return {"ring": int(j), "label": labels[j], "value": float(v[j]),
                "rate": float(v[j]) / n_keep if n_keep else None, "ci95": [lo, hi]}

    return {"weighted": bool(weighted), "values": v.tolist(), "total": total, "stat_chi2": s_obs,
            "p_value": p_mc, "method": "monte_carlo", "n_sim": int(n_sim), "seed": int(seed),
            "p_chi2_asymptotic": p_asym, "max": ext(int(np.argmax(v))), "min": ext(int(np.argmin(v))),
            "max_over_min_rate": (float(v.max() / v.min()) if v.min() > 0 else None)}


def ring_point(counts: np.ndarray, n_keep: int, labels=None, state: str = "T", **extra) -> dict:
    """Per-ring record at an operating point: raw three-class counts + derived unweighted / weighted
    per-ring failures + both uniformity tests + caller-supplied block-level readings.
    state selects RING_CLASS_WEIGHTS[state] for the weighted parts; the default "T" is bitwise
    unchanged (no state key is added to the output)."""
    counts = np.asarray(counts, dtype=np.int64)
    unw = counts.sum(axis=0)
    wt = RING_CLASS_WEIGHTS[state]
    wtd = sum(wt[c] * counts[i] for i, c in enumerate(RING_CLASSES))
    out = {"n_keep": int(n_keep), **extra,
           "X": counts[0].tolist(), "Y": counts[1].tolist(), "Z": counts[2].tolist(),
           "fail_unweighted": unw.tolist(), "fail_weighted": [float(x) for x in wtd],
           "uniformity": {"unweighted": ring_uniformity_test(counts, n_keep, weighted=False, labels=labels),
                          "weighted": ring_uniformity_test(counts, n_keep, weighted=True, labels=labels,
                                                           state=state)}}
    return out


def summarize(first_layer: np.ndarray, decoded: dict, windows: list[int], targets: list[float],
              rounds: int, confidences: tuple[str, ...] = ("g_eff", "g_eff_aug"), *,
              ring_pairs=None, ring_labels=None, keep_per_ring_curve: bool = False) -> dict:
    """Summary: per W, the no-threshold point plus the maximum retention at each target error rate for
    each confidence; W >= rounds+1 uses the zero-syndrome baseline.

    decoded: dict of arrays indexed over all N shots, containing 'decoded' (bool) / 'resid' (uint16) /
    'raw_obs' (uint16) and the confidence arrays.
    Structure: windows[W][metric] = {no_gap_filter, raw_undecoded_err, <conf>: {targets, _curve}}
    (_curve for the caller to drop after persisting), metric in {any, weighted} - these two sections
    are bitwise unchanged from the original convention.
    Every W additionally carries windows[W][m] for m in PER_STATE_METRICS = (per_ring,
    per_ring_weighted) (per-state metrics, operating point chosen on any, see per_ring_at):
      non-pure-hard window = {selection: "any", no_gap_filter, raw_undecoded_err,
                              <conf>: {targets: {t: {point, wilson_upper}}}}
      (with keep_per_ring_curve=True an extra _curve sits under <conf> for the caller to persist and
      drop; default off, so callers need no change);
      pure-hard window = {fail_count, err, err_ci95} (raw observables).
    There is also windows[W]["per_ring_counts"] (per-ring three-class counts, ring order =
    ring_order, classes as listed):
      non-pure-hard window = {ring_order, classes, selection: "any", no_gap_filter: ring_point,
                              <conf>: {targets: {t: {point: ring_point | None, wilson_upper: ring_point | None}}}};
      ring_point carries tau/retention, per-ring X/Y/Z counts, fail_unweighted/fail_weighted, both
      uniformity tests, and the block-level readings fail_any_count/err and block_weighted_count/err
      (= 1 - prod(1 - w), the weighted convention) at the same operating point.
      With keep_per_ring_curve=True an extra _events (the ring_events table) sits under <conf> for the
      caller to persist per tau and drop.
      pure-hard window = {ring_order, classes, point: ring_point} (raw observables).
    """
    N = len(first_layer)
    out = {"N": int(N), "windows": {}}
    fm = failure_metrics(decoded["resid"], ring_pairs=ring_pairs)
    fm_raw = failure_metrics(decoded["raw_obs"], ring_pairs=ring_pairs)
    codes = ring_class_codes(decoded["resid"], ring_pairs=ring_pairs)
    codes_raw = ring_class_codes(decoded["raw_obs"], ring_pairs=ring_pairs)
    labels = default_ring_labels(codes.shape[1]) if ring_labels is None else list(ring_labels)
    rc_head = {"ring_order": labels, "classes": dict(RING_CLASS_DOC)}
    confidences = tuple(c for c in confidences if c in decoded)
    for W in windows:
        hard = first_layer > W
        row = {"hard_keep": int(hard.sum()), "hard_retention": float(hard.mean())}
        if W >= rounds + 1:
            # pure hard postselection: no decoding needed; cross-check against the decoded result
            # (the zero-syndrome Relay prediction should be all zero)
            for name in ("any", "weighted"):
                e = float(fm_raw[name][hard].sum())
                row[name] = {"fail_count": e, "err": e / max(1, hard.sum()),
                             "err_ci95": list(wilson_interval(e, int(hard.sum())))}
            row["decoded_equals_raw"] = bool(np.array_equal(decoded["resid"][hard], decoded["raw_obs"][hard]))
            for m in PER_STATE_METRICS:
                e = float(fm_raw[m][hard].sum())
                row[m] = {"fail_count": e, "err": e / max(1, hard.sum()),
                          "err_ci95": list(wilson_interval(e, int(hard.sum())))}
            nh = int(hard.sum())
            cnt = ring_counts_top(ring_events(hard, np.zeros(N), codes_raw), nh)
            row["per_ring_counts"] = {**rc_head, "point": ring_point(
                cnt, nh, labels, retention=float(hard.mean()),
                fail_any_count=float(fm_raw["any"][hard].sum()),
                fail_any_err=float(fm_raw["any"][hard].sum()) / max(1, nh),
                block_weighted_count=float(fm_raw["weighted"][hard].sum()),
                block_weighted_err=float(fm_raw["weighted"][hard].sum()) / max(1, nh))}
        else:
            if not decoded["decoded"][hard].all():
                raise ValueError(f"W={W}: not all hard-postselected samples are decoded (needs min_layer <= {W})")
            for name in ("any", "weighted"):
                e = float(fm[name][hard].sum())
                row[name] = {
                    "no_gap_filter": {"fail_count": e, "err": e / max(1, hard.sum()),
                                      "err_ci95": list(wilson_interval(e, int(hard.sum())))},
                    "raw_undecoded_err": float(fm_raw[name][hard].mean()) if hard.any() else None,
                }
                for conf in confidences:
                    cur = sweep(N, hard, decoded[conf], fm[name])
                    row[name][conf] = {
                        "targets": {f"{t:.0e}": {"point": max_retention_at(cur, t),
                                                 "wilson_upper": max_retention_at(cur, t, conservative=True)}
                                    for t in targets},
                        "_curve": cur}
            for m in PER_STATE_METRICS:
                e = float(fm[m][hard].sum())
                pr = {"selection": "any",
                      "no_gap_filter": {"fail_count": e, "err": e / max(1, hard.sum()),
                                        "err_ci95": list(wilson_interval(e, int(hard.sum())))},
                      "raw_undecoded_err": float(fm_raw[m][hard].mean()) if hard.any() else None}
                for conf in confidences:
                    cur_any = row["any"][conf]["_curve"]
                    cum = sorted_cumsum(hard, decoded[conf], fm[m])
                    pr[conf] = {"targets": {f"{t:.0e}": {"point": per_ring_at(cur_any, cum, t),
                                                         "wilson_upper": per_ring_at(cur_any, cum, t,
                                                                                     conservative=True)}
                                            for t in targets}}
                    if keep_per_ring_curve:
                        pr[conf]["_curve"] = per_state_curve(cur_any, cum)
                row[m] = pr
            nh = int(hard.sum())
            ev0 = ring_events(hard, np.zeros(N), codes)
            rc = {**rc_head, "selection": "any",
                  "no_gap_filter": ring_point(ring_counts_top(ev0, nh), nh, labels,
                                              retention=float(hard.mean()),
                                              fail_any_count=float(fm["any"][hard].sum()),
                                              fail_any_err=float(fm["any"][hard].sum()) / max(1, nh),
                                              block_weighted_count=float(fm["weighted"][hard].sum()),
                                              block_weighted_err=float(fm["weighted"][hard].sum()) / max(1, nh))}
            for conf in confidences:
                cur_any = row["any"][conf]["_curve"]
                cur_w = row["weighted"][conf]["_curve"]          # same tau grid: block-level 1-prod(1-w)
                ev = ring_events(hard, decoded[conf], codes)     # read at the any operating point

                tg = {}
                for t in targets:
                    entry = {}
                    for key, cons in (("point", False), ("wilson_upper", True)):
                        j = _select_index(cur_any, t, conservative=cons)
                        if j is None:
                            entry[key] = None
                            continue
                        nk = int(cur_any["n_keep"][j])
                        entry[key] = ring_point(ring_counts_top(ev, nk), nk, labels,
                                                tau=float(cur_any["tau"][j]), retention=float(cur_any["retention"][j]),
                                                fail_any_count=float(cur_any["fail_count"][j]),
                                                fail_any_err=float(cur_any["err"][j]),
                                                block_weighted_count=float(cur_w["fail_count"][j]),
                                                block_weighted_err=float(cur_w["err"][j]))
                    tg[f"{t:.0e}"] = entry
                rc[conf] = {"targets": tg}
                if keep_per_ring_curve:
                    rc[conf]["_events"] = ev
            row["per_ring_counts"] = rc
        out["windows"][str(W)] = row
    return out
