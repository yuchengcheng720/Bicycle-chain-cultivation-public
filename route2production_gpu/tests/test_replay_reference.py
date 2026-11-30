# -*- coding: utf-8 -*-
"""Pinned replay-check reference (production ledger values).

Replay check: rerun a wave with its public seed; the accepted count and the wave
``chunk_digest_sha`` must equal the production ledger. This module pins those values
for the two replay waves and, for wave 1916, its four retained rows (the retained-row
fields carried by ``wave_reduced.npz``; timing fields are excluded by construction --
the wave file does not store them).

The pure-pinning tests always run (CPU only). The replay comparison activates when
``R2P_REPLAY_DIR`` is set to ``<wave_dir>=<wave_id>[,<wave_dir2>=<wave_id2>...]``,
where ``<wave_dir>`` is a ``--production-out`` directory containing ``wave_reduced.npz``.
"""
from __future__ import annotations

import os
import re

import pytest

from route2production_gpu import _paths

#: wave_id -> pinned production-ledger values (seed / shots / chunk / accepted / chunk_digest_sha).
PINNED = {
    0:    {"seed": 650001221, "shots": 819200, "chunk": 16384, "accepted": 45743,
           "chunk_digest_sha": "42327a8556fa42b0c56f79787b7a81bd3ab465864531e3e058021a2da3b64ff4"},
    1916: {"seed": 650003137, "shots": 819200, "chunk": 16384, "accepted": 45682,
           "chunk_digest_sha": "7721def14bbb631ce528db288869ea5f9d8b13ad7ecaaaba71216d22970e1c8a"},
}

#: wave_id -> retained rows of the pinned waves (bench_store.row_mask rule:
#: accepted & (fail_prob != 0 | any(fail_prob_rings != 0))); timing fields excluded.
#: Wave 0 has no retained rows.
RETAINED_ROWS = {
    1916: [
        {'rows_acc_dets_packed': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 1, 0, 0, 148, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 128, 18, 0, 5, 192, 2, 0, 0, 0, 20, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 18, 0, 5, 0, 20, 0, 4, 0, 36, 0, 146, 0, 0, 0, 0, 0, 0, 0, 9, 128, 2, 40, 1, 0, 0, 0, 4, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 64], 'rows_accepted': True, 'rows_chunk': 23, 'rows_converged': True, 'rows_decode_ok': True, 'rows_decoded': True, 'rows_fail_prob': 0.9990234375, 'rows_fail_prob_rings': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 'rows_first_layer': 4, 'rows_frame': 769271, 'rows_g_eff': -115.6000747680664, 'rows_g_eff_aug': -125.48506927490234, 'rows_gap': -115.6000747680664, 'rows_gap_aug': -115.6000747680664, 'rows_index': 2975, 'rows_iterations': 123, 'rows_q_balanced': -125.48506927490234, 'rows_wave': 1916, 'rows_weight': 1.0},
        {'rows_acc_dets_packed': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 208, 32, 36, 0, 0, 0, 0, 2, 128, 33, 72, 0, 0, 0, 32, 133, 68, 16, 0, 0, 0, 80, 144, 42, 39, 0, 0, 0, 0, 32, 164, 17, 74, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 18, 0, 0, 0, 0, 0, 80, 0, 0, 0, 0, 2, 32, 8, 129, 6, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 2, 16, 192, 9, 32, 0, 0, 0, 0, 0, 8, 10, 32], 'rows_accepted': True, 'rows_chunk': 30, 'rows_converged': True, 'rows_decode_ok': True, 'rows_decoded': True, 'rows_fail_prob': 0.9990234375, 'rows_fail_prob_rings': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 'rows_first_layer': 4, 'rows_frame': 259813, 'rows_g_eff': -139.562255859375, 'rows_g_eff_aug': -149.56256103515625, 'rows_gap': -139.562255859375, 'rows_gap_aug': -139.562255859375, 'rows_index': 7311, 'rows_iterations': 131, 'rows_q_balanced': -149.56256103515625, 'rows_wave': 1916, 'rows_weight': 1.0},
        {'rows_acc_dets_packed': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 144, 42, 40, 0, 0, 0, 0, 0, 1, 84, 0, 0, 0, 2, 33, 1, 0, 0, 0, 144, 36, 5, 64, 2, 0, 0, 0, 0, 128, 2, 0, 128, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 146, 0, 40, 0, 4, 0, 0, 0, 10, 129, 16, 0, 0, 16, 0, 72, 128, 20, 0, 4, 16, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 130, 2, 40, 1, 16, 0, 0, 0, 72, 0, 0, 0, 0, 0, 0], 'rows_accepted': True, 'rows_chunk': 41, 'rows_converged': True, 'rows_decode_ok': True, 'rows_decoded': True, 'rows_fail_prob': 0.9990234375, 'rows_fail_prob_rings': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 'rows_first_layer': 5, 'rows_frame': 976235, 'rows_g_eff': -172.53274536132812, 'rows_g_eff_aug': -182.53306579589844, 'rows_gap': -172.53274536132812, 'rows_gap_aug': -172.53274536132812, 'rows_index': 14147, 'rows_iterations': 131, 'rows_q_balanced': -182.53306579589844, 'rows_wave': 1916, 'rows_weight': 1.0},
        {'rows_acc_dets_packed': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 64, 0, 32, 1, 64, 0, 0, 0, 0, 1, 64, 0, 0, 16, 0, 0, 68, 0, 160, 64, 32, 0, 0, 0, 0, 16, 0, 72, 64, 0, 16, 0, 16, 32, 2, 32, 0, 0, 0, 128, 4, 0, 0, 0, 1, 6, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40, 0, 0, 0, 8, 0, 0, 0, 0, 0, 132, 0, 66, 0, 0, 0, 16, 128, 64, 33, 144, 0, 0, 4, 16, 0, 0, 0, 0, 25, 128, 0, 0, 0, 32, 0, 0, 50, 0, 1, 0], 'rows_accepted': True, 'rows_chunk': 49, 'rows_converged': True, 'rows_decode_ok': True, 'rows_decoded': True, 'rows_fail_prob': 0.9990234375, 'rows_fail_prob_rings': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 'rows_first_layer': 4, 'rows_frame': 380223, 'rows_g_eff': -72.5231704711914, 'rows_g_eff_aug': -82.26898956298828, 'rows_gap': -72.5231704711914, 'rows_gap_aug': -72.5231704711914, 'rows_index': 14806, 'rows_iterations': 114, 'rows_q_balanced': -82.26898956298828, 'rows_wave': 1916, 'rows_weight': 1.0}    ],
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_pinned_values_wellformed():
    assert sorted(PINNED) == [0, 1916]
    for wave, p in PINNED.items():
        assert _HEX64.match(p["chunk_digest_sha"]), wave
        assert p["seed"] > 0 and 0 < p["accepted"] <= p["shots"], wave
        assert p["shots"] % p["chunk"] == 0, wave
    # wave 0 has no retained rows (all its accepted shots had fail_prob == 0)
    assert RETAINED_ROWS.get(0, []) == []
    assert len(RETAINED_ROWS[1916]) == 4


def test_retained_rows_invariants():
    for wave, rows in RETAINED_ROWS.items():
        for row in rows:
            assert row["rows_wave"] == wave
            assert row["rows_accepted"] is True and row["rows_weight"] == 1.0
            assert row["rows_fail_prob"] != 0 or any(r != 0 for r in row["rows_fail_prob_rings"])
            assert row["rows_decode_ok"] in (True, False)


def _verify_wave_dir(wave_dir, wave_id):
    """Compare a replayed wave directory against the pinned values -> list of problems."""
    import numpy as np

    from route2production_gpu.campaign import common

    p = PINNED[wave_id]
    problems = []
    path = wave_dir / "wave_reduced.npz"
    if not path.is_file():
        return [f"{wave_id}: {path} not found"]
    info, probs = common.check_wave_reduced(path, shots=p["shots"], chunk=p["chunk"],
                                            min_layer=_min_layer())
    problems += [f"{wave_id}: {m}" for m in probs]
    if info.get("n_accepted") != p["accepted"]:
        problems.append(f"{wave_id}: accepted {info.get('n_accepted')} != pinned {p['accepted']}")
    if info.get("chunk_digest_sha") != p["chunk_digest_sha"]:
        problems.append(f"{wave_id}: chunk_digest_sha {info.get('chunk_digest_sha')} "
                        f"!= pinned {p['chunk_digest_sha']}")
    rows = RETAINED_ROWS.get(wave_id, [])
    if rows and not problems:
        with np.load(path, allow_pickle=False) as z:
            for j, row in enumerate(rows):
                for k, v in row.items():
                    if k == "rows_wave":
                        # A single-wave replay artifact omits the constant wave
                        # column (the production retained-rows file pools waves
                        # and carries it); the wave identity is fixed by the
                        # replay-dir spec itself.
                        continue
                    got = z[f"{k}"][j]
                    got = got.tolist() if got.ndim else got.item()
                    if got != v:
                        problems.append(f"{wave_id}: retained row {j} field {k}: {got} != {v}")
    return problems


def _min_layer() -> int:
    from route2production_gpu.config import defaults as D

    return int(D.CIRCUIT_MIN_LAYER)


def test_replay_check():
    """Bitwise replay check; skipped unless R2P_REPLAY_DIR points at replay outputs."""
    spec = os.environ.get("R2P_REPLAY_DIR", "").strip()
    if not spec:
        pytest.skip("R2P_REPLAY_DIR not set (no replay output to verify)")
    _paths.ensure_deps()
    from pathlib import Path

    problems = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        dir_s, _, wave_s = part.rpartition("=")
        wave_id = int(wave_s)
        assert wave_id in PINNED, f"unknown pinned wave {wave_id}"
        problems += _verify_wave_dir(Path(dir_s), wave_id)
    assert not problems, "\n".join(problems)
