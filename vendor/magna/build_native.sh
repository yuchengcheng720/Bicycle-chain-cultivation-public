#!/bin/bash
# Host-native build of the patched magna (no wheel, no docker, no setuptools):
# <out_dir>/magna/ = the Python package + _native*.so compiled by the host compiler.
# Default patch series = the full SERIES chain (v5); -u truncates it (e.g. -u selmany1).
# Default optimisation flags "-march=native -flto=auto -fno-semantic-interposition" are the flags the
# production core was built with; same translation units and base flags as the patched setup.py
# (-std=c++17 -O3 -DNDEBUG plus the five -include fixes).
# Acceptance of a rebuilt core is the bitwise wave replay documented with the GPU reproduction chain
# (route2production_gpu/), NOT a fixed sha256: a different compiler or CPU is expected to give a
# different (still valid) core once the replay passes. The actual sha256 is printed and recorded in
# BUILD_INFO.txt together with the applied patch series.
#
# usage: build_native.sh [-s <upstream>] [-p <python>] [-x "<flags>"] [-u <stage>] <out_dir>
#   -s <upstream>  as prepare_source.sh (default: the vendored magna-5684747-src.tar.gz)
#   -p <python>    the interpreter the core will be imported from (headers + EXT_SUFFIX); default python3
#   -x "<flags>"   optimisation flags (default "-march=native -flto=auto -fno-semantic-interposition")
#   -u <stage>     passed to prepare_source.sh (default v5)
#   <out_dir>      must not contain magna/ yet.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC_ARG="$HERE/magna-5684747-src.tar.gz"
PY=python3
EXTRA="-march=native -flto=auto -fno-semantic-interposition"
UPTO=v5
while getopts "s:p:x:u:" o; do case $o in s) SRC_ARG=$OPTARG;; p) PY=$OPTARG;; x) EXTRA=$OPTARG;; u) UPTO=$OPTARG;; *) exit 2;; esac; done
shift $((OPTIND - 1))
[ $# -eq 1 ] || { echo "usage: $0 [-s upstream] [-p python] [-x flags] [-u stage] <out_dir>" >&2; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
[ ! -e "$OUT/magna" ] || { echo "$OUT/magna exists" >&2; exit 1; }
CXX=${CXX:-g++}

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
bash "$HERE/prepare_source.sh" -u "$UPTO" "$SRC_ARG" "$WORK/src"
INC=$("$PY" -I -c "import sysconfig; print(sysconfig.get_path('include'))")
SUF=$("$PY" -I -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
mkdir -p "$OUT/magna"
rsync -a --exclude native --exclude '__pycache__' --exclude '*.so' "$WORK/src/core/magna/" "$OUT/magna/"
BASE="-std=c++17 -O3 -DNDEBUG -fPIC -shared -include optional -include limits -include cstdint -include algorithm -include cstring"
cd "$WORK/src/core/magna/native"
UNITS=$(find . -name '*.cpp' | sort)
"$CXX" --version | head -1
echo "$CXX $BASE $EXTRA -I$INC <$(echo $UNITS | wc -w) units> -o $OUT/magna/_native$SUF"
# shellcheck disable=SC2086
"$CXX" $BASE $EXTRA -I"$INC" $UNITS -o "$OUT/magna/_native$SUF"
SHA=$(sha256sum "$OUT/magna/_native$SUF" | cut -d' ' -f1)
{ echo "built by build_native.sh";
  echo "cxx: $("$CXX" --version | head -1)"; echo "flags: $BASE $EXTRA";
  echo "python: $("$PY" -I -c 'import sys; print(sys.version.split()[0])')";
  echo "patch series: $(paste -sd' ' "$WORK/src/.bc_patch_series")"; echo "so sha256: $SHA"; } \
  > "$OUT/magna/BUILD_INFO.txt"
echo "so sha256 $SHA"
echo "note: accept this core by the wave replay (see route2production_gpu docs), not by hash"
