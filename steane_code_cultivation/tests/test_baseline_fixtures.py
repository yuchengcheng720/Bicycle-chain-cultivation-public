# -*- coding: utf-8 -*-
"""Pin the six upstream-reference circuit fixtures byte-for-byte.

The files in tests/baseline/ are the reference circuits of the vendored
gen/cultiv chain (see _vendor/PROVENANCE.md); the byte-level equivalence
tests compare against them, so any drift here must be a conscious decision.
"""
import hashlib
from pathlib import Path

BASELINE = Path(__file__).resolve().parent / "baseline"

FIXTURE_SHA256 = {
    "gidney_d3_cult.stim":
        "7398720515a96bb44871040dd1c6f6b6cf5889285ffccce1ff98109bc2deb391",
    "gidney_d3_cult_degenerate.stim":
        "bd964426f089d72d576df3cbab26b7848324f11a9205d4130713926bfe48218d",
    "gidney_d3_cult_degenerate_noisy.stim":
        "b32925688c3230d6514fe7040d2cf3c70040ddfdb348bc6151cd4b26db901a76",
    "gidney_d3_cult_noisy.stim":
        "a2ad872eb9b4e2a9891ce1932efeaad2d2c17cbff758c037c0d9148c1a9dd5cf",
    "gidney_d3_cult_unitary.stim":
        "775585d75f2a8eec622210aeb5d275bae4403adec991a05db9b519f5ad59fb9b",
    "gidney_d3_cult_unitary_noisy.stim":
        "36312c3f2c49007e82f1e18e52b1ae4f02a124d0ee5d423cc85b71ff94a34f21",
}


def test_baseline_fixtures_match_pins():
    for name, want in FIXTURE_SHA256.items():
        data = (BASELINE / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == want, f"{name} drifted"
        # the fixtures were persisted in Windows text mode
        assert data.count(b"\r") > 0, f"{name} lost its CRLF line endings"
