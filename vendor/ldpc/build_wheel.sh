#!/bin/bash
# Build ldpc 2.4.1+bc.osdcs1 (cp313, manylinux_2_28 x86-64) from upstream commit d342996 + ldpc-2.4.1-bc.osdcs1.diff.
#
# usage: build_wheel.sh <upstream_ldpc_checkout> <out_dir>
#   <upstream_ldpc_checkout>: git clone https://github.com/quantumgizmos/ldpc.git && git -C ldpc checkout d3429964cd4ffe1abfc041c6ec8b8425cb174f40
#     (= PyPI ldpc 2.4.1; the PyPI sdist is incomplete and cannot be used). The checkout is never modified.
#   <out_dir>: receives the repaired wheel and build.log.
# Requires docker and the image pinned below (pulled by digest). The container runs with --rm and a CPU/memory cap;
# the patched copy (a temp dir, honours TMPDIR) is mounted read-only and built inside the container; only <out_dir>
# is mounted writable.
# Compile flags = PyPI wheel flags (setup.py -std=c++2a -O3 + CPython sysconfig -g -O3 -fno-strict-overflow -fPIC,
# GCC 14.2.1 defaults -march=x86-64 -mtune=generic; no FMA, no fast-math) plus explicit -ffp-contract=off.
set -euo pipefail
UPSTREAM_COMMIT=d3429964cd4ffe1abfc041c6ec8b8425cb174f40
IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$1" && pwd)
OUT=$(mkdir -p "$2" && cd "$2" && pwd)

if [ -d "$SRC/.git" ]; then
  got=$(git -C "$SRC" rev-parse HEAD)
  [ "$got" = "$UPSTREAM_COMMIT" ] || { echo "upstream checkout is at $got, expected $UPSTREAM_COMMIT" >&2; exit 1; }
  [ -z "$(git -C "$SRC" status --porcelain)" ] || { echo "upstream checkout is dirty" >&2; exit 1; }
fi
# pre-patch anchors (upstream files at d342996)
( cd "$SRC" && sha256sum -c "$HERE/upstream_files.sha256" )

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
rsync -a --exclude .git --exclude build "$SRC/" "$WORK/src/"
( cd "$WORK/src" && patch -p1 --no-backup-if-mismatch < "$HERE/ldpc-2.4.1-bc.osdcs1.diff" )
SDE=$(git -C "$SRC" log -1 --format=%ct 2>/dev/null || echo 1765202615)

docker run --rm --cpus 4 --memory 8g --network bridge \
  -e HOME=/tmp -e SOURCE_DATE_EPOCH="$SDE" \
  -v "$WORK/src":/work/src:ro -v "$OUT":/work/out "$IMAGE" bash -euo pipefail -c '
    /opt/python/cp313-cp313/bin/python -m venv /tmp/v
    /tmp/v/bin/pip install -q numpy==2.5.3 cython==3.2.2 setuptools==80.9.0 wheel==0.45.1 auditwheel==6.4.0
    gcc --version | head -1
    # setuptools uses $CXXFLAGS INSTEAD of the sysconfig CFLAGS for C++ compiles, so pass the full PyPI set + -ffp-contract=off
    export CXXFLAGS="$(/tmp/v/bin/python -c "import sysconfig; print(sysconfig.get_config_var(\"CFLAGS\"))") -ffp-contract=off"
    echo "CXXFLAGS=$CXXFLAGS"
    cp -a /work/src /tmp/src && cd /tmp/src
    /tmp/v/bin/pip wheel -v --no-deps --no-build-isolation . -w /tmp/raw
    /tmp/v/bin/auditwheel repair /tmp/raw/*.whl -w /work/out
    chown -R '"$(id -u):$(id -g)"' /work/out
  ' 2>&1 | tee "$OUT/build.log"
ls -l "$OUT"/*.whl
sha256sum "$OUT"/*.whl
