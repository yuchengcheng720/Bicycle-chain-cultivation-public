#!/bin/bash
# Build relay-bp-bc (relay-bp 0.2.2 renamed to relay_bp_bc + vendored patch series), cp313 manylinux_2_28 x86-64.
#
# usage: build_wheel.sh <relay_bp-0.2.2.tar.gz> <out_dir> [fast|ref|fast-v3]
#   <relay_bp-0.2.2.tar.gz>: the PyPI sdist (pip download relay-bp==0.2.2 --no-deps --no-binary :all:),
#                            sha256 checked below. Never modified (extracted into a temp dir).
#   <out_dir>: receives the wheel and build.log.
#   variant  fast    (default) patches 0001-0004, version 0.2.2+bc.fast1, baseline x86-64 + fat LTO + codegen-units=1
#            ref     patches 0001-0002 only (rename + per-row seeded entry, NO speedups, upstream release profile),
#                    version 0.2.2+bc.ref1 -- the reference build for gate B fixtures; never installed into .venv
#            fast-v3 like fast plus RUSTFLAGS="-C target-cpu=x86-64-v3", version 0.2.2+bc.fast1.v3 (optional, not default)
# Toolchain: the host Rust toolchain directory is mounted read-only into the container (RUST_SYSROOT, default
#   `rustc --print sysroot`; must report RUST_VERSION_EXPECTED). Crates are fetched by cargo --locked inside the
#   container (Cargo.lock from the sdist). maturin is pip-installed at a pinned version.
# Requires docker and the image pinned below (by digest). The container runs with --rm and a CPU/memory cap; the
# patched copy is mounted read-only and built inside the container; only <out_dir> is mounted writable.
set -euo pipefail
SDIST_SHA256=be47a267b87f20bf2545cf744646c5f6abbbac5425f4221586449f9f3355d892
IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae
MATURIN_VERSION=1.15.0
RUST_VERSION_EXPECTED="rustc 1.99.0 (b940084d7 2026-09-28)"
SDE=1792454400   # SOURCE_DATE_EPOCH = 2026-10-20T00:00:00Z (fixed, for reproducible wheel timestamps)

HERE=$(cd "$(dirname "$0")" && pwd)
SDIST=$(realpath "$1")
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
VARIANT=${3:-fast}

echo "$SDIST_SHA256  $SDIST" | sha256sum -c -
RUST_SYSROOT=${RUST_SYSROOT:-$(rustc --print sysroot)}
got=$("$RUST_SYSROOT/bin/rustc" -V)
[ "$got" = "$RUST_VERSION_EXPECTED" ] || { echo "rustc is '$got', expected '$RUST_VERSION_EXPECTED'" >&2; exit 1; }

case "$VARIANT" in
  fast)    PATCHES="0001 0002 0003 0004"; VERSION="0.2.2+bc.fast1";    RUSTFLAGS_IN="" ;;
  ref)     PATCHES="0001 0002";           VERSION="0.2.2+bc.ref1";     RUSTFLAGS_IN="" ;;
  fast-v3) PATCHES="0001 0002 0003 0004"; VERSION="0.2.2+bc.fast1.v3"; RUSTFLAGS_IN="-C target-cpu=x86-64-v3" ;;
  *) echo "unknown variant $VARIANT" >&2; exit 2 ;;
esac

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
tar xzf "$SDIST" -C "$WORK"
mv "$WORK/relay_bp-0.2.2" "$WORK/src"
# Step 0 (not a patch file): rename the Python package directory; drop the optional `stim` subpackage
# (needs beliefmatching, unused here). Patch 0001 then edits the names inside the files.
( cd "$WORK/src" && mv src/relay_bp src/relay_bp_bc && rm -rf src/relay_bp_bc/stim )
for p in $PATCHES; do
  ( cd "$WORK/src" && patch -p1 --no-backup-if-mismatch -s < "$HERE"/$p-*.patch )
done
# 0001 sets version 0.2.2+bc.fast1; the other variants get their own local label so wheel names never collide.
sed -i "s/^version = \"0.2.2+bc.fast1\"$/version = \"$VERSION\"/" "$WORK/src/pyproject.toml"
grep -q "^version = \"$VERSION\"$" "$WORK/src/pyproject.toml"
echo "variant=$VARIANT patches=$PATCHES version=$VERSION RUSTFLAGS='$RUSTFLAGS_IN'"

docker run --rm --cpus 4 --memory 8g --network bridge \
  -e HOME=/tmp -e SOURCE_DATE_EPOCH="$SDE" -e RUSTFLAGS="$RUSTFLAGS_IN" \
  -v "$WORK/src":/work/src:ro -v "$RUST_SYSROOT":/opt/rust:ro -v "$OUT":/work/out "$IMAGE" bash -euo pipefail -c '
    /opt/python/cp313-cp313/bin/python -m venv /tmp/v
    /tmp/v/bin/pip install -q maturin=='"$MATURIN_VERSION"'
    export PATH=/opt/rust/bin:/tmp/v/bin:$PATH CARGO_HOME=/tmp/cargo
    rustc -V; cargo -V; maturin --version; ldd --version | sed -n 1p
    cp -a /work/src /tmp/src && cd /tmp/src
    maturin build --release --locked --compatibility manylinux_2_28 \
      -i /opt/python/cp313-cp313/bin/python --out /tmp/wh
    cp /tmp/wh/*.whl /work/out/
    chown -R '"$(id -u):$(id -g)"' /work/out
  ' 2>&1 | tee "$OUT/build.log"
ls -l "$OUT"/*.whl
sha256sum "$OUT"/*.whl
