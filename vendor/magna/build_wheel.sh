#!/bin/bash
# Build magna-quantum 0.1.0+bc.selmany1 (cp313, manylinux_2_28 x86-64) from upstream itpyi/magna commit 5684747
# + magna-5684747-bc.selmany1.diff, inside the pinned manylinux docker image (portable flags, no -march=native).
#
# usage: build_wheel.sh [-s <upstream>] [-x "<extra flags>"] <out_dir>
#   -s <upstream>  upstream source: a git checkout at 56847478c840… (clean), an unpacked tree, or a .tar.gz;
#                  default: the vendored ./magna-5684747-src.tar.gz (git archive of that commit, packaging files + core/).
#   -x "<flags>"   extra compile+link flags (env MAGNA_BC_EXTRA_FLAGS of the patched setup.py);
#                  default "-g0 -flto=auto -fno-semantic-interposition" (portable x86-64 baseline, LTO; -g0 drops the
#                  -g that CPython sysconfig CFLAGS adds, 47 MB -> ~2 MB .so).
#                  e.g. -x "-g0 -flto=auto -fno-semantic-interposition -march=x86-64-v3" (AVX2 hosts only).
#   <out_dir>      receives the repaired wheel and build.log.
# Requires docker and the image pinned below (same digest as decoder ldpc_patch). Container: --rm, 4 CPUs, 8 GB;
# the patched copy is mounted read-only, only <out_dir> is writable. SOURCE_DATE_EPOCH = upstream commit time.
# For a host-native build (remote, no docker, -march=native) use build_native.sh instead.
set -euo pipefail
UPSTREAM_COMMIT=56847478c840395735146ef1e1ccdc3d8aedc10f
SDE=1792085289   # git log -1 --format=%ct 5684747
IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae
HERE=$(cd "$(dirname "$0")" && pwd)
SRC_ARG="$HERE/magna-5684747-src.tar.gz"
EXTRA="-g0 -flto=auto -fno-semantic-interposition"
while getopts "s:x:" o; do case $o in s) SRC_ARG=$OPTARG;; x) EXTRA=$OPTARG;; *) exit 2;; esac; done
shift $((OPTIND - 1))
[ $# -eq 1 ] || { echo "usage: $0 [-s upstream] [-x flags] <out_dir>" >&2; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd)

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
bash "$HERE/prepare_source.sh" -u selmany1 "$SRC_ARG" "$WORK/src"

docker run --rm --cpus 4 --memory 8g --network bridge \
  -e HOME=/tmp -e SOURCE_DATE_EPOCH="$SDE" -e MAGNA_BC_EXTRA_FLAGS="$EXTRA" \
  -v "$WORK/src":/work/src:ro -v "$OUT":/work/out "$IMAGE" bash -euo pipefail -c '
    /opt/python/cp313-cp313/bin/python -m venv /tmp/v
    /tmp/v/bin/pip install -q setuptools==80.9.0 wheel==0.45.1 auditwheel==6.4.0
    gcc --version | head -1
    echo "MAGNA_BC_EXTRA_FLAGS=$MAGNA_BC_EXTRA_FLAGS"
    cp -a /work/src /tmp/src && cd /tmp/src
    /tmp/v/bin/pip wheel -v --no-deps --no-build-isolation . -w /tmp/raw
    /tmp/v/bin/auditwheel repair /tmp/raw/*.whl -w /work/out
    chown -R '"$(id -u):$(id -g)"' /work/out
  ' 2>&1 | tee "$OUT/build.log"
ls -l "$OUT"/*.whl
sha256sum "$OUT"/*.whl
