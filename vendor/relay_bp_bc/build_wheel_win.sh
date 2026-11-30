#!/bin/bash
# Cross-build relay-bp-bc (relay-bp 0.2.2 renamed to relay_bp_bc + vendored patch series) for Windows x86-64
# (wheel tag win_amd64), CPython 3.12 and 3.13, on a Linux host. No Microsoft toolchain / SDK is downloaded:
# the Rust target is x86_64-pc-windows-gnullvm, linked by llvm-mingw (UCRT variant, clang + lld + mingw-w64
# headers/import libs, Apache-2.0 WITH LLVM-exception / ZPL / public domain), so the .pyd imports only system DLLs
# (KERNEL32, ntdll, the UCRT api-ms-win-crt-* forwarders, bcryptprimitives, ...) plus python3XX.dll.
# The python3XX.dll import libraries come from python.org's own NuGet packages (`python` 3.12.10 / 3.13.12).
#
# usage: build_wheel_win.sh <relay_bp-0.2.2.tar.gz> <out_dir> <dl_dir> [fast|ref]
#   <relay_bp-0.2.2.tar.gz>: the PyPI sdist (sha256 checked; never modified, extracted into a temp dir)
#   <out_dir>: receives the two wheels (cp312, cp313) and build.log
#   <dl_dir>:  holds the three pinned downloads below (sha256 checked; fetch commands in relay_patch/README.md):
#                llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz  (github.com/mstorsjo/llvm-mingw release 20260922)
#                python.3.12.10.nupkg, python.3.13.12.nupkg            (api.nuget.org, package `python`, by python.org)
#                maturin-1.15.0-py3-none-manylinux_2_12_x86_64.manylinux2010_x86_64.musllinux_1_1_x86_64.whl (PyPI)
#   variant   fast (default) patches 0001-0004, version 0.2.2+bc.fast1 (same patch set / profile as the Linux wheel)
#             ref            patches 0001-0002 only, version 0.2.2+bc.ref1 (optional same-machine reference; not shipped)
# Toolchain: host Rust sysroot mounted read-only (must be RUST_VERSION_EXPECTED and have the rust-std component for
#   x86_64-pc-windows-gnullvm: `rustup target add x86_64-pc-windows-gnullvm`). Crates are fetched on the HOST by
#   `cargo fetch --locked` (checksums from the sdist's Cargo.lock) into a temp CARGO_HOME; the container then runs
#   with --network none and `--frozen` (hermetic). Baseline x86-64 (no target-cpu), no FMA.
set -euo pipefail
SDIST_SHA256=be47a267b87f20bf2545cf744646c5f6abbbac5425f4221586449f9f3355d892
IMAGE=python:3.13-bookworm@sha256:073ffebb96ae4d0ed73ccad59f08c47bd84af8a79f5258130f8458ac50ad9ff4  # gcc = host linker for build scripts; glibc 2.36 for llvm-mingw
LLVM_MINGW=llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64
LLVM_MINGW_SHA256=bb7bb7654b33d5aa8712acb837c963b2e0c56352560c76105270a3268c665c21
NUPKG_312=python.3.12.10.nupkg
NUPKG_312_SHA256=0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8
NUPKG_313=python.3.13.12.nupkg
NUPKG_313_SHA256=389c0228afbb3530f6cd079f5cec44139b1441dd51c85ec704f7a63f1c9f3802
MATURIN_WHL=maturin-1.15.0-py3-none-manylinux_2_12_x86_64.manylinux2010_x86_64.musllinux_1_1_x86_64.whl
MATURIN_WHL_SHA256=653020a63525bb224e5ab0adf02e17a2e08bc86dbea7fc1399c9a56d7529b99e
RUST_VERSION_EXPECTED="rustc 1.99.0 (b940084d7 2026-09-28)"
TARGET=x86_64-pc-windows-gnullvm
SDE=1792454400   # SOURCE_DATE_EPOCH = 2026-10-20T00:00:00Z (fixed, for reproducible wheel timestamps)

HERE=$(cd "$(dirname "$0")" && pwd)
SDIST=$(realpath "$1")
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
DL=$(cd "$3" && pwd)
VARIANT=${4:-fast}

echo "$SDIST_SHA256  $SDIST" | sha256sum -c -
( cd "$DL" && printf '%s  %s\n' "$LLVM_MINGW_SHA256" "$LLVM_MINGW.tar.xz" "$NUPKG_312_SHA256" "$NUPKG_312" \
    "$NUPKG_313_SHA256" "$NUPKG_313" "$MATURIN_WHL_SHA256" "$MATURIN_WHL" | sha256sum -c - )
RUST_SYSROOT=${RUST_SYSROOT:-$(rustc --print sysroot)}
got=$("$RUST_SYSROOT/bin/rustc" -V)
[ "$got" = "$RUST_VERSION_EXPECTED" ] || { echo "rustc is '$got', expected '$RUST_VERSION_EXPECTED'" >&2; exit 1; }
[ -d "$RUST_SYSROOT/lib/rustlib/$TARGET/lib" ] || { echo "missing rust-std for $TARGET (rustup target add $TARGET)" >&2; exit 1; }

case "$VARIANT" in
  fast) PATCHES="0001 0002 0003 0004"; VERSION="0.2.2+bc.fast1" ;;
  ref)  PATCHES="0001 0002";           VERSION="0.2.2+bc.ref1" ;;
  *) echo "unknown variant $VARIANT" >&2; exit 2 ;;
esac

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
tar xzf "$SDIST" -C "$WORK"
mv "$WORK/relay_bp-0.2.2" "$WORK/src"
# Step 0 (same as build_wheel.sh): rename the Python package directory; drop the optional `stim` subpackage.
( cd "$WORK/src" && mv src/relay_bp src/relay_bp_bc && rm -rf src/relay_bp_bc/stim )
for p in $PATCHES; do
  ( cd "$WORK/src" && patch -p1 --no-backup-if-mismatch -s < "$HERE"/$p-*.patch )
done
sed -i "s/^version = \"0.2.2+bc.fast1\"$/version = \"$VERSION\"/" "$WORK/src/pyproject.toml"
grep -q "^version = \"$VERSION\"$" "$WORK/src/pyproject.toml"
echo "variant=$VARIANT patches=$PATCHES version=$VERSION target=$TARGET"
tar xJf "$DL/$LLVM_MINGW.tar.xz" -C "$WORK"
# python3XX.lib (MSVC-format import library of python3XX.dll; lld reads it directly) from the official NuGet packages
mkdir -p "$WORK/pylibs/312" "$WORK/pylibs/313"
python3 - "$DL/$NUPKG_312" "$WORK/pylibs/312" 312 "$DL/$NUPKG_313" "$WORK/pylibs/313" 313 <<'PY'
import sys, zipfile
a = sys.argv[1:]
for pkg, out, v in zip(a[0::3], a[1::3], a[2::3]):
    with zipfile.ZipFile(pkg) as z, open(f"{out}/python{v}.lib", "wb") as f:
        f.write(z.read(f"tools/libs/python{v}.lib"))
PY
sha256sum "$WORK"/pylibs/*/*.lib
# crates: fetched on the host (network), verified against Cargo.lock checksums; the build itself is offline
CARGO_HOME="$WORK/cargo" "$RUST_SYSROOT/bin/cargo" fetch --locked --manifest-path "$WORK/src/Cargo.toml" -q

docker run --rm --cpus 4 --memory 8g --network none \
  -e HOME=/tmp -e SOURCE_DATE_EPOCH="$SDE" \
  -v "$WORK/src":/work/src:ro -v "$RUST_SYSROOT":/opt/rust:ro -v "$WORK/$LLVM_MINGW":/opt/llvm-mingw:ro \
  -v "$WORK/pylibs":/work/pylibs:ro -v "$WORK/cargo":/work/cargo:ro -v "$DL/$MATURIN_WHL":/work/$MATURIN_WHL:ro \
  -v "$OUT":/work/out "$IMAGE" bash -euo pipefail -c '
    unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS   # would override the per-target rustflags below
    python -m venv /tmp/v
    /tmp/v/bin/pip install -q --disable-pip-version-check --no-index /work/'"$MATURIN_WHL"'
    cp -a /work/cargo /tmp/cargo
    export PATH=/opt/rust/bin:/opt/llvm-mingw/bin:/tmp/v/bin:$PATH CARGO_HOME=/tmp/cargo
    export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
    # +crt-static: link llvm-mingw libunwind statically (else the .pyd imports libunwind.dll, absent on Windows);
    # --no-insert-timestamp: PE header TimeDateStamp = 0 (reproducible). Neither changes code generation.
    FLAGS="-C target-feature=+crt-static -C link-arg=-Wl,--no-insert-timestamp"
    rustc -V; cargo -V; maturin --version; x86_64-w64-mingw32-clang --version | sed -n 1p; ld.lld --version
    cp -a /work/src /tmp/src && cd /tmp/src
    for v in 12 13; do
      # maturin supplies the interpreter config (bundled sysconfig); python3$v.lib is found via -L
      CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_RUSTFLAGS="-L native=/work/pylibs/3$v $FLAGS" CARGO_TARGET_DIR=/tmp/target3$v \
        maturin build --release --frozen --target '"$TARGET"' -i python3.$v --out /tmp/wh
    done
    cp /tmp/wh/*.whl /work/out/
    chown -R '"$(id -u):$(id -g)"' /work/out
  ' 2>&1 | tee "$OUT/build.log"
ls -l "$OUT"/*.whl
sha256sum "$OUT"/*.whl
