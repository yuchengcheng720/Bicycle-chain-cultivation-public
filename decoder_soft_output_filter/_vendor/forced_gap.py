# -*- coding: utf-8 -*-
"""Forced-gap core: sub-problem builders and verification for the sector BP-OSD soft output.

Definitions (as in the authors' earlier in-house soft-output decoder this module was adapted
from, called "the reference" below; it is not third-party code):
  S(e)      = sum e*log(p/(1-p))                    frozen log-prior score (higher = more likely)
  same      = BP-OSD solve of [H; A] e = [s; l_relay]   (the Relay-predicted logical class)
  forced_i  = BP-OSD solve of [H; A_i] e = [s; 1-l_i]   (only bit i forced opposite, other logical bits free)
  gap       = S(same) - max_i S(forced_i)
  G_eff     = Relay converged and every sub-problem passed verified_decode ? gap : 0
  Q_balanced= G_eff - 2.4*log1p(I_Relay)^0.9       (the reference's empirical ranking quantity, kept for
                                                    comparison only; SoftOutputDecoder uses the -inf convention)

Changes relative to the reference: (1) build_same/build_forced drop the hard-coded "exactly 6 logical
rows" assumption - the number of observable rows k is arbitrary (each sector of this circuit has 6 rows,
same shape as the reference; bit_index runs over 0..k-1); (2) soft_scores takes forced columns of width
k; (3) the reference's gap_two_sector is not ported - both sectors of this circuit carry observables,
and the per-sector-min generalisation lives in soft_output_decoder.combine_sector_gaps.
BPOSD_KWARGS, correction_score and verified_decode are the reference originals.

Performance split (behaviour is bitwise unchanged): build_same/build_forced are split into a "matrix
part" (stack_same_matrix / stack_forced_matrix, depending only on the sector H, A and the bit index,
pre-built once and reused) and a "syndrome part" (same_syndrome / forced_syndrome, one vector per
sub-problem); the two build_* functions assemble exactly these four parts, with return values bitwise
identical to the unsplit versions (pinned by tests).
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np
from scipy import sparse

# ---- reference values (CS30: minimum_sum + OSD_CS(30)) ----
BPOSD_KWARGS = MappingProxyType({
    "bp_method": "minimum_sum",
    "ms_scaling_factor": 1.0,
    "max_iter": 10,
    "osd_method": "OSD_CS",
    "osd_order": 30,
})


def _check_logical(observables, relay_bits) -> np.ndarray:
    logical = np.asarray(relay_bits, dtype=np.uint8)
    if observables.shape[0] != logical.shape[0] or observables.shape[0] < 1:
        raise ValueError("A rows must match relay_bits length (>= 1)")
    return logical


def stack_same_matrix(H, A):
    """[H; A] (uint8 CSR): matrix of the same problem and of the augmented (a) problem; depends only on the sector."""
    return sparse.vstack((sparse.csr_matrix(H), sparse.csr_matrix(A)), format="csr", dtype=np.uint8)


def stack_forced_matrix(H, A, bit_index: int):
    """[H; A_i] (uint8 CSR): matrix of the forced_i problem; depends only on the sector and the bit index."""
    observables = sparse.csr_matrix(A)
    k = observables.shape[0]
    if k < 1:
        raise ValueError("A rows must match relay_bits length (>= 1)")
    if not isinstance(bit_index, (int, np.integer)) or not 0 <= bit_index < k:
        raise ValueError(f"bit_index must be in 0..{k - 1}")
    return sparse.vstack((sparse.csr_matrix(H), observables.getrow(bit_index)), format="csr", dtype=np.uint8)


def same_syndrome(syndrome, relay_bits) -> np.ndarray:
    """Augmented syndrome [s; l_relay] of the same problem (uint8)."""
    logical = np.asarray(relay_bits, dtype=np.uint8)
    return np.concatenate((np.asarray(syndrome, dtype=np.uint8), logical)).astype(np.uint8, copy=False)


def forced_syndrome(syndrome, relay_bits, bit_index: int) -> np.ndarray:
    """Augmented syndrome [s; 1-l_i] of the forced_i problem (uint8)."""
    logical = np.asarray(relay_bits, dtype=np.uint8)
    forced = np.asarray([1 - int(logical[bit_index])], dtype=np.uint8)
    return np.concatenate((np.asarray(syndrome, dtype=np.uint8), forced)).astype(np.uint8, copy=False)


def build_same_problem(H, A, syndrome, relay_bits):
    """Append all logical equations for the Relay-predicted class."""
    _check_logical(sparse.csr_matrix(A), relay_bits)
    return stack_same_matrix(H, A), same_syndrome(syndrome, relay_bits)


def build_forced_problem(H, A, syndrome, relay_bits, bit_index: int):
    """Append only A[i], forcing bit i opposite while leaving the other bits free."""
    observables = sparse.csr_matrix(A)
    _check_logical(observables, relay_bits)
    k = observables.shape[0]
    if not isinstance(bit_index, (int, np.integer)) or not 0 <= bit_index < k:
        raise ValueError(f"bit_index must be in 0..{k - 1}")
    return stack_forced_matrix(H, A, bit_index), forced_syndrome(syndrome, relay_bits, bit_index)


def correction_score(correction, probabilities) -> float:
    """Evaluate the frozen log-prior score S(e) (reference original)."""
    bits = np.asarray(correction, dtype=np.float64)
    priors = np.asarray(probabilities, dtype=np.float64)
    log_ratio = np.log(priors / (1.0 - priors))
    if bits.shape != priors.shape:
        raise ValueError("correction and probabilities must be equal-length vectors")
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("correction must be binary")
    return float(bits @ log_ratio)


def soft_scores(same_scores, forced_scores, relay_converged, relay_iterations):
    """G, G_eff, Q_balanced (reference formulas; number of forced columns = k)."""
    same = np.asarray(same_scores, dtype=np.float64)
    forced = np.asarray(forced_scores, dtype=np.float64)
    converged = np.asarray(relay_converged, dtype=bool)
    iterations = np.asarray(relay_iterations, dtype=np.int64)
    if forced.ndim != 2 or forced.shape[0] != len(same):
        raise ValueError("forced_scores must have shape (len(same_scores), k)")
    gap = same - np.max(forced, axis=1)
    effective = np.where(converged, gap, 0.0)
    q_balanced = effective - 2.4 * np.log1p(iterations.astype(np.float64)) ** 0.9
    return gap, effective, q_balanced


def verified_decode(decoder, matrix, syndrome: np.ndarray):
    """A correction must reproduce the augmented syndrome; on failure return None (reference convention:
    record the failure, do not raise)."""
    width = int(matrix.shape[1])
    raw = np.asarray(decoder.decode(syndrome))
    if raw.shape != (width,) or np.any((raw != 0) & (raw != 1)):
        return None
    reproduced = np.asarray(matrix @ raw, dtype=np.uint8).reshape(-1) & 1
    if not np.array_equal(reproduced, syndrome):
        return None
    return raw.astype(np.uint8, copy=False)
