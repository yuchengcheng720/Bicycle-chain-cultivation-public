"""Integrity pins for the vendored third-party artifacts.

Every wheel and licence file shipped under ``vendor/`` and
``THIRD_PARTY_LICENSES/``, the ldpc and relay patches, the magna source tarball,
the c2 and v5 magna patches and the wheel build scripts are pinned here by
sha256. The three magna selmany diffs are pinned indirectly: their md5
fingerprints in ``vendor/magna/SERIES`` are re-verified by
``test_magna_series_fingerprints`` (``SERIES`` itself is not hash-pinned). A
mismatch means the file differs from the pinned bytes of this release.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

WHEEL_SHA256 = {
    "vendor/ldpc/wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        "6e3c0038555552099c8dba0c9486e80a54c459d89e05f686dd30c9d38c4cc4bb",
    "vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl":
        "0fd97fbe738d3b3b89c28cbb2b39cb2793b516a99b6aa241008edb11855d54f4",
    "vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl":
        "090502aa04bda6e4ec23c15d3118ee5fcc4a7c0fc49a6ad7ac19f157ba79603d",
    "vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        "536c35e2481e41b671995ac273333b5416f04697a290d3e5e2092e1078e1ff43",
    "vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl":
        "4c25b9675c9811b9e8855f262023801a44eb971c9a2970bb9af17d51e437580c",
}

# wheel -> member glob -> sha256 of the compiled extension inside the wheel
WHEEL_MEMBER_SHA256 = {
    "vendor/ldpc/wheels/ldpc-2.4.1+bc.osdcs1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl": {
        "ldpc/bposd_decoder/_bposd_decoder*.so":
            "d4b817e7c6b71c168222995e3730a2e30654d1c91c47a880ce31856b06978541",
    },
    "vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-manylinux_2_28_x86_64.whl": {
        "relay_bp_bc/_relay_bp_bc*.so":
            "51a7644dd4e0721e1a2ad660b285981479ad924045125ca107dfafe3eae5ccea",
    },
    "vendor/relay_bp_bc/wheels/relay_bp_bc-0.2.2+bc.fast1-cp313-cp313-win_amd64.whl": {
        "relay_bp_bc/_relay_bp_bc*.pyd":
            "63e7e4d9bdfe2f7ac8fadfdf58d601c3112b542fb5eb671bebd1dee11057e581",
    },
    "vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl": {
        "magna/_native*.so":
            "b7027352bf1a85424c3cf35dabc17337fa1955a310fec6e27b6df52b89dc14a6",
    },
    "vendor/magna/wheels/magna_quantum-0.1.0+bc.selmany1-cp313-cp313-win_amd64.whl": {
        "magna/_native*.pyd":
            "a66ea83b85b79fc1aed5f5bf15adfe9d3e1c8641bb8d2798dd5cc9bf2d3ee38d",
    },
}

FILE_SHA256 = {
    "vendor/ldpc/ldpc-2.4.1-bc.osdcs1.diff":
        "ef100e4b96d042c5b4e0e8192f98e1a0a4b8fe90f42cd49c0785d309d17577b6",
    "vendor/relay_bp_bc/0001-rename-and-packaging.patch":
        "96b3e42a51e220a80f9230d4ceac6381b94664c913935c584c9241e02fb919aa",
    "vendor/relay_bp_bc/0002-per-row-seeded-entry.patch":
        "a1d0b60b839e6e0b3b7d738c761584944ad3f41be8b6ad6abdde67cef16bcbd4",
    "vendor/relay_bp_bc/0003-exact-speedups.patch":
        "1bf3b02d41fbd57b943bcb42d42c844ec7ced00af136effc234b084cfd0097b8",
    "vendor/relay_bp_bc/0004-release-profile-lto.patch":
        "ee9667f1dc9907adb6942b0b98dafd803a75dff280be1d3e022db369c9ed9745",
    "vendor/magna/magna-5684747-src.tar.gz":
        "af634d0ee527c537b5b9a7dd483ccb2cd3fa19db68ccefabcbfdd0be6a7f9823",
    "vendor/magna/sample_selected_many.hpp":
        "b76e7e83aa54e42102f23f497df5c424d21079103461278f70317aa39da535b5",
    "vendor/magna/devbuild_c2_delta.patch":
        "ab51f07888a48ecda8c38e6ab71033456086aca2be8dbf1c0ae892fef847584d",
    "vendor/magna/v5.patch":
        "511292ba3d7710af24cb06a0d5c7bf69ecf4c08ddd3c3a233c84528e2d72bce1",
    # build scripts: ldpc verbatim; relay and magna differ from the originals as documented in
    # vendor/relay_bp_bc/PROVENANCE.md and vendor/magna/PROVENANCE.md ("Build scripts")
    "vendor/ldpc/build_wheel.sh":
        "776d35d9b61593ed517834b431d02cd77d78b9b174a5667206d5d1d3485633e0",
    "vendor/relay_bp_bc/build_wheel.sh":
        "4ea4b5eb1d77e2f457d3a661f9eccc3c088f4592d686875485c91a1b44716954",
    "vendor/relay_bp_bc/build_wheel_win.sh":
        "6e83127f6341c0008f1d1454530a66a6d31aaf93607be553ae529b2797b83a47",
    "vendor/magna/build_wheel.sh":
        "fa4c4727a88961c12b19f0852614ea0b61f2fcda6e665b6b5a3b7b4c8e5008df",
    "vendor/magna/build_wheel_win.sh":
        "725d85097c65da8dd6f83237ecf6d275f2594b30e6d8e573c055fbd225e7c8f1",
    "vendor/magna/win_pctype_shim.c":
        "8781fee815469b9e8340bdcca64ea706f9b2101884bd47a61376ff409e5fbbb5",
    "THIRD_PARTY_LICENSES/LICENSE.gidney":
        "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411",
    "THIRD_PARTY_LICENSES/LICENSE.ldpc":
        "8e3a6c34477756c5abb278c153e25b447edc334145716e83f4ed121beadd03bb",
    "THIRD_PARTY_LICENSES/LICENSE.magna":
        "3f3d9e0024b1921b067d6f7f88deb4a60cbe7a78e76c64e3f1d7fc3b779b9d04",
    "THIRD_PARTY_LICENSES/LICENSE.relay-bp":
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "THIRD_PARTY_LICENSES/LICENSE.tridec":
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_files_exist_and_match_pins():
    missing = [rel for rel in {*WHEEL_SHA256, *FILE_SHA256} if not (REPO / rel).is_file()]
    assert not missing, f"missing vendored files: {missing}"
    for rel, want in FILE_SHA256.items():
        assert _sha256(REPO / rel) == want, f"{rel} does not match its pin"


def test_wheels_match_pins_and_extensions():
    for rel, want in WHEEL_SHA256.items():
        assert _sha256(REPO / rel) == want, f"{rel} does not match its pin"
    for rel, members in WHEEL_MEMBER_SHA256.items():
        with zipfile.ZipFile(REPO / rel) as zf:
            names = zf.namelist()
            for pattern, want in members.items():
                hits = [n for n in names if fnmatch.fnmatch(n, pattern)]
                assert len(hits) == 1, f"{rel}: member pattern {pattern!r} matched {hits}"
                got = hashlib.sha256(zf.read(hits[0])).hexdigest()
                assert got == want, f"{rel}!{hits[0]} does not match its pin"


def test_magna_series_fingerprints():
    """The SERIES file pins itself: every listed patch matches its fingerprint."""
    series = REPO / "vendor" / "magna" / "SERIES"
    rows = []
    for line in series.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(line.split())
    assert len(rows) == 5, f"expected 5 patch steps, got {len(rows)}"
    stages = [r[1] for r in rows]
    assert stages == ["selmany1", "selmany2", "selmany3", "c2", "v5"]
    for file, _stage, kind, anchor, *_ in rows:
        p = REPO / "vendor" / "magna" / file
        assert p.is_file(), f"missing {file}"
        h = hashlib.md5() if kind == "md5" else hashlib.sha256()
        h.update(p.read_bytes())
        got = h.hexdigest()
        assert got.startswith(anchor), f"{file} {kind}={got} does not match anchor {anchor}"


@pytest.mark.slow
@pytest.mark.posix_only
def test_magna_patch_chain_applies():
    """prepare_source.sh applies the full five-step chain onto the vendored tarball."""
    script = REPO / "vendor" / "magna" / "prepare_source.sh"
    if shutil.which("bash") is None or shutil.which("patch") is None:
        pytest.skip("bash and patch are required")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "src"
        proc = subprocess.run(
            ["bash", str(script), str(REPO / "vendor" / "magna" / "magna-5684747-src.tar.gz"), str(dest)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        marker = (dest / "core" / "magna" / "native" / "runtime" / "file_execution.hpp").read_text(
            encoding="utf-8", errors="replace").splitlines()
        # the v5 step flips the runtime-flag default: this line must read `return true;`
        assert any(ln.strip() == "if(!value || !*value) return true;" for ln in marker), (
            "v5 default-flag flip not present after applying the chain"
        )
        assert (dest / ".bc_patch_series").read_text(encoding="utf-8").split() == [
            "magna-5684747-bc.selmany1.diff", "magna-5684747-bc.selmany2.diff",
            "magna-5684747-bc.selmany3.diff", "devbuild_c2_delta.patch", "v5.patch",
        ]


# --- c2: the shipped derived patch versus the original (not shipped) patch ---------------------
#
# The original c2 patch carried deep historical file headers and applied with `patch -p6`; the
# shipped `devbuild_c2_delta.patch` is the same patch with its file headers rewritten to the
# standard `a/...`, `b/...` form for `patch -p1`. C2_HUNK_BODY_SHA256 is the sha256 of the
# original patch normalised by `_patch_hunk_body` (definition repeated in
# vendor/magna/PROVENANCE.md); the derived patch matching it proves that the two patches differ
# only in their file-header lines.
C2_ORIGINAL_SHA256 = "020a6f4c9aa4036f99df2c6706be00fe422271468a112c97bd1d5ec3ad8a60c1"
C2_HUNK_BODY_SHA256 = "27c35928543e4e1a091b2051770114a123f6946f1a5c2283a2c2055ff1e2f229"
C2_ORIGINAL_ENV = "MAGNA_C2_ORIGINAL_PATCH"

_HUNK_HEADER = re.compile(rb"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def _patch_hunk_body(data: bytes) -> bytes:
    """Keep only the hunks of a unified diff, dropping every file-header line.

    The patch is split into lines at LF, each kept byte for byte with its line ending. A line
    matching ``@@ -a[,b] +c[,d] @@`` opens a hunk; it and the following lines up to the
    announced old/new line counts (b and d, default 1; a ``' '`` line counts for both sides,
    ``'-'`` for old only, ``'+'`` for new only) are kept, as are ``\\ No newline at end of
    file`` markers. Every other line (``diff ...``, ``--- ...``, ``+++ ...``) is a file header
    and is dropped. The kept lines are concatenated in order.
    """
    out = []
    old = new = 0
    for line in data.splitlines(keepends=True):
        if old > 0 or new > 0:
            tag = line[:1]
            if tag == b" ":
                old -= 1
                new -= 1
            elif tag == b"-":
                old -= 1
            elif tag == b"+":
                new -= 1
            elif tag != b"\\":
                raise ValueError(f"malformed hunk line: {line[:60]!r}")
            out.append(line)
            continue
        if line.startswith(b"\\"):
            out.append(line)
            continue
        m = _HUNK_HEADER.match(line)
        if m:
            old = int(m.group(1)) if m.group(1) is not None else 1
            new = int(m.group(2)) if m.group(2) is not None else 1
            out.append(line)
    return b"".join(out)


def test_magna_c2_derived_patch_hunk_body():
    """The derived -p1 c2 patch has exactly the hunk body of the original -p6 patch."""
    data = (REPO / "vendor" / "magna" / "devbuild_c2_delta.patch").read_bytes()
    assert hashlib.sha256(_patch_hunk_body(data)).hexdigest() == C2_HUNK_BODY_SHA256
    # the dropped lines are exactly the standard a/ b/ headers of the 10 touched files
    headers = [ln for ln in data.splitlines() if ln.startswith((b"diff ", b"--- ", b"+++ "))]
    files = [ln.split()[-1][2:] for ln in headers if ln.startswith(b"diff ")]
    assert len(files) == 10 and len(headers) == 30
    for f in files:
        assert f.startswith(b"core/magna/native/")
        assert b"diff -ruN a/" + f + b" b/" + f in headers
        assert any(ln.startswith(b"--- a/" + f + b"\t") for ln in headers)
        assert any(ln.startswith(b"+++ b/" + f + b"\t") for ln in headers)


def _tree_bytes(root: Path) -> dict:
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mode & 0o777)
        for p in sorted(root.rglob("*")) if p.is_file()
    }


@pytest.mark.slow
@pytest.mark.posix_only
def test_magna_c2_derived_patch_tree_equivalence():
    """Optional full check: apply the original c2 patch (-p6) and the derived one (-p1) to two
    copies of the selmany3 tree and compare the results byte for byte. Runs only when
    $MAGNA_C2_ORIGINAL_PATCH points to the original patch (not shipped)."""
    orig = os.environ.get(C2_ORIGINAL_ENV)
    if not orig:
        pytest.skip(f"set {C2_ORIGINAL_ENV} to the original c2 patch to run this check")
    orig_path = Path(orig)
    orig_bytes = orig_path.read_bytes()
    assert hashlib.sha256(orig_bytes).hexdigest() == C2_ORIGINAL_SHA256
    assert hashlib.sha256(_patch_hunk_body(orig_bytes)).hexdigest() == C2_HUNK_BODY_SHA256
    if shutil.which("bash") is None or shutil.which("patch") is None:
        pytest.skip("bash and patch are required")
    magna = REPO / "vendor" / "magna"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "selmany3"
        proc = subprocess.run(
            ["bash", str(magna / "prepare_source.sh"), "-u", "selmany3",
             str(magna / "magna-5684747-src.tar.gz"), str(base)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        trees = {}
        for name, patch_file, strip in (("original", orig_path, "-p6"),
                                         ("derived", magna / "devbuild_c2_delta.patch", "-p1")):
            dest = Path(tmp) / name
            shutil.copytree(base, dest, symlinks=True)
            with patch_file.open("rb") as fh:
                proc = subprocess.run(
                    ["patch", strip, "--no-backup-if-mismatch", "--quiet"],
                    cwd=dest, stdin=fh, capture_output=True,
                )
            assert proc.returncode == 0, (name, proc.stdout, proc.stderr)
            trees[name] = _tree_bytes(dest)
        assert trees["original"].keys() == trees["derived"].keys()
        differing = [k for k in trees["original"] if trees["original"][k] != trees["derived"][k]]
        assert not differing, f"trees differ in {differing}"
        assert trees["derived"] != _tree_bytes(base), "c2 changed nothing"
