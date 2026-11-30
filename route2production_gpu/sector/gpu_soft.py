# -*- coding: utf-8 -*-
"""Sector gap combination (route2production_gpu single route;
the production subset of the authors' GPU development code: only combine_gaps, the function the
production path calls).
"""
from __future__ import annotations

__all__ = ["combine_gaps"]


def combine_gaps(same, forced, aug):
    """Batched counterpart of the soft_output_decoder.combine_sector_gaps + decode_unique combination (with the
    assertion-basis simplification: both sectors have an observable, the identity is evaluated directly by definition). same (B,2), forced/aug (B,2,k) -> gap, gap_aug."""
    total_same = same.sum(1, keepdim=True)          # (B,1)
    forced_total = forced + (total_same - same).unsqueeze(2)   # (B,2,k)
    gap = total_same.squeeze(1) - forced_total.reshape(forced.shape[0], -1).max(1).values
    aug_total = aug + (total_same - same).unsqueeze(2)
    gap_aug = total_same.squeeze(1) - aug_total.reshape(aug.shape[0], -1).max(1).values
    return gap, gap_aug
