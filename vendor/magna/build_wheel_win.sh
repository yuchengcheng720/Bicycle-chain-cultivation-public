#!/bin/bash
# Cross-build magna-quantum 0.1.0+bc.selmany1 for Windows x86-64 (wheel tag win_amd64), CPython 3.12 and 3.13, on a
# Linux host, from the same upstream source + the same patch as build_wheel.sh (prepare_source.sh). No Microsoft
# toolchain / SDK is downloaded: the C++ extension is compiled and linked by llvm-mingw (UCRT variant: clang + lld +
# libc++ + mingw-w64 headers/import libs; Apache-2.0 WITH LLVM-exception / ZPL / public domain), with libc++ and
# libunwind linked statically (-static), so the .pyd imports only python3XX.dll, KERNEL32.dll and the UCRT
# api-ms-win-crt-* forwarders (Windows 10+ built-ins; no vcruntime140, no libc++/libunwind/libwinpthread DLL).
# The python3XX.dll import libraries and the Windows CPython headers come from python.org's own NuGet packages
# (`python` 3.12.10 / 3.13.12), as in decoder_soft_output_filter/_vendor/relay_patch/build_wheel_win.sh.
#
# usage: build_wheel_win.sh [-s <upstream>] [-x "<flags>"] <out_dir> <dl_dir>
#   -s <upstream>  as prepare_source.sh (default: the vendored ./magna-5684747-src.tar.gz)
#   -x "<flags>"   optimisation flags for compile+link; default "-g0 -flto" (portable x86-64 baseline, full LTO;
#                  clang's spelling of the Linux wheel's "-g0 -flto=auto"; -fno-semantic-interposition is ELF-only)
#   <out_dir>      receives the two wheels (cp312, cp313) and build.log
#   <dl_dir>       holds the pinned downloads below (sha256 checked; fetch commands in ../PROVENANCE.md "Windows"):
#                    llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64.tar.xz  (github.com/mstorsjo/llvm-mingw release 20260922)
#                    python.3.12.10.nupkg, python.3.13.12.nupkg            (api.nuget.org, package `python`, by python.org)
#                    setuptools-80.9.0-py3-none-any.whl, wheel-0.45.1-py3-none-any.whl (PyPI; same versions as the
#                    Linux wheel build; used only for build_py, the dist-info metadata and `wheel pack`)
# Compile line (per Python version, 6 translation units, one clang++ call):
#   x86_64-w64-mingw32-clang++ -std=c++17 -O3 -DNDEBUG -fno-strict-overflow -include optional -include limits
#     -include cstdint -include algorithm -include cstring <flags> -I<nupkg tools/include> <units> -shared -static
#     -o _native.cp3XX-win_amd64.pyd <nupkg tools/libs/python3XX.lib> -Wl,--no-insert-timestamp -Wl,-s
#   = the patched setup.py's non-MSVC flags + -fno-strict-overflow (CPython's Linux sysconfig CFLAGS, which the Linux
#   wheel also got) + link-only options (-static: libc++/libunwind into the .pyd; --no-insert-timestamp: PE header
#   TimeDateStamp 0, reproducible; -s: no COFF symbol table). No -march (x86-64 baseline). setup.py itself is NOT used
#   for compiling (its win32 branch is MSVC-only); it is used for build_py and metadata only.
#   Plus one link shim, ./win_pctype_shim.c (Windows only, not part of the magna patch): defines __pctype_func /
#   __imp___pctype_func inside the .pyd so libc++'s classic ctype<char> table (used by std::regex in magna's parser)
#   never dangles after a setlocale() elsewhere in the process (e.g. `import numpy`); the build fails if the .pyd
#   still imports __pctype_func. See the file header and ../PROVENANCE.md "Windows".
# Container: python:3.13-bookworm (pinned digest; llvm-mingw needs glibc >= 2.34), --rm, --network none, 4 CPUs, 8 GB.
# SOURCE_DATE_EPOCH = upstream commit time (same as build_wheel.sh). Two consecutive builds give byte-identical wheels.
set -euo pipefail
UPSTREAM_COMMIT=56847478c840395735146ef1e1ccdc3d8aedc10f
SDE=1792085289   # git log -1 --format=%ct 5684747 (same as build_wheel.sh)
VERSION=0.1.0+bc.selmany1
IMAGE=python:3.13-bookworm@sha256:073ffebb96ae4d0ed73ccad59f08c47bd84af8a79f5258130f8458ac50ad9ff4
LLVM_MINGW=llvm-mingw-20260922-ucrt-ubuntu-22.04-x86_64
LLVM_MINGW_SHA256=bb7bb7654b33d5aa8712acb837c963b2e0c56352560c76105270a3268c665c21
NUPKG_312=python.3.12.10.nupkg
NUPKG_312_SHA256=0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8
NUPKG_313=python.3.13.12.nupkg
NUPKG_313_SHA256=389c0228afbb3530f6cd079f5cec44139b1441dd51c85ec704f7a63f1c9f3802
SETUPTOOLS_WHL=setuptools-80.9.0-py3-none-any.whl
SETUPTOOLS_WHL_SHA256=062d34222ad13e0cc312a4c02d73f059e86a4acbfbdea8f8f76b28c99f306922
WHEEL_WHL=wheel-0.45.1-py3-none-any.whl
WHEEL_WHL_SHA256=708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248

HERE=$(cd "$(dirname "$0")" && pwd)
SRC_ARG="$HERE/magna-5684747-src.tar.gz"
EXTRA="-g0 -flto"
while getopts "s:x:" o; do case $o in s) SRC_ARG=$OPTARG;; x) EXTRA=$OPTARG;; *) exit 2;; esac; done
shift $((OPTIND - 1))
[ $# -eq 2 ] || { echo "usage: $0 [-s upstream] [-x flags] <out_dir> <dl_dir>" >&2; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
DL=$(cd "$2" && pwd)

( cd "$DL" && printf '%s  %s\n' "$LLVM_MINGW_SHA256" "$LLVM_MINGW.tar.xz" "$NUPKG_312_SHA256" "$NUPKG_312" \
    "$NUPKG_313_SHA256" "$NUPKG_313" "$SETUPTOOLS_WHL_SHA256" "$SETUPTOOLS_WHL" "$WHEEL_WHL_SHA256" "$WHEEL_WHL" \
    | sha256sum -c - )

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
bash "$HERE/prepare_source.sh" -u selmany1 "$SRC_ARG" "$WORK/src"
tar xJf "$DL/$LLVM_MINGW.tar.xz" -C "$WORK"
# Windows CPython headers (tools/include, incl. the Windows pyconfig.h) and python3XX.lib (MSVC-format import library
# of python3XX.dll; lld reads it directly) from the official NuGet packages
python3 -I - "$DL/$NUPKG_312" "$WORK/py/312" 312 "$DL/$NUPKG_313" "$WORK/py/313" 313 <<'PY'
import os, sys, zipfile
a = sys.argv[1:]
for pkg, out, v in zip(a[0::3], a[1::3], a[2::3]):
    with zipfile.ZipFile(pkg) as z:
        for n in z.namelist():
            if (n.startswith("tools/include/") and not n.endswith("/")) or n == f"tools/libs/python{v}.lib":
                dst = os.path.join(out, n[len("tools/"):])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(z.read(n))
PY
sha256sum "$WORK"/py/*/libs/*.lib "$WORK"/py/*/include/pyconfig.h

docker run --rm --cpus 4 --memory 8g --network none \
  -e HOME=/tmp -e SOURCE_DATE_EPOCH="$SDE" -e EXTRA="$EXTRA" -e VERSION="$VERSION" \
  -v "$WORK/src":/work/src:ro -v "$WORK/$LLVM_MINGW":/opt/llvm-mingw:ro -v "$WORK/py":/work/py:ro \
  -v "$DL/$SETUPTOOLS_WHL":/work/whl/$SETUPTOOLS_WHL:ro -v "$DL/$WHEEL_WHL":/work/whl/$WHEEL_WHL:ro \
  -v "$HERE/win_pctype_shim.c":/work/win_pctype_shim.c:ro -v "$OUT":/work/out "$IMAGE" bash -euo pipefail -c '
    umask 022
    python -m venv /tmp/v
    /tmp/v/bin/pip install -q --disable-pip-version-check --no-index /work/whl/*.whl
    export PATH=/opt/llvm-mingw/bin:$PATH
    x86_64-w64-mingw32-clang++ --version | sed -n 1p; ld.lld --version
    /tmp/v/bin/python -c "import setuptools, wheel; print(\"setuptools\", setuptools.__version__, \"wheel\", wheel.__version__)"
    cp -a /work/src /tmp/src && cd /tmp/src
    # pure-Python part and dist-info metadata exactly as setuptools 80.9.0 lays them out for the Linux wheel
    /tmp/v/bin/python setup.py -q build_py --build-lib /tmp/bl 2>&1 | grep -v -i "deprecat\|^ *\*\|^$" || true
    mkdir /tmp/meta
    /tmp/v/bin/python -c "from setuptools import build_meta as b; open(\"/tmp/di\", \"w\").write(b.prepare_metadata_for_build_wheel(\"/tmp/meta\"))" >/dev/null
    DI=$(cat /tmp/di)
    [ "$DI" = "magna_quantum-$VERSION.dist-info" ] || { echo "unexpected dist-info $DI" >&2; exit 1; }
    rm -f /tmp/meta/$DI/WHEEL
    BASE="-std=c++17 -O3 -DNDEBUG -fno-strict-overflow -include optional -include limits -include cstdint -include algorithm -include cstring"
    LINK="-shared -static -Wl,--no-insert-timestamp -Wl,-s"
    UNITS=$(cd core/magna/native && find . -name "*.cpp" | sort)
    # link shim (see win_pctype_shim.c): stable classic "C" ctype table for libc++ (std::regex \s etc.)
    x86_64-w64-mingw32-clang -std=c11 -O2 -g0 -fno-lto -c /work/win_pctype_shim.c -o /tmp/win_pctype_shim.o
    for v in 312 313; do
      PYD=_native.cp$v-win_amd64.pyd
      echo "x86_64-w64-mingw32-clang++ $BASE $EXTRA -I/work/py/$v/include <$(echo $UNITS | wc -w) units> win_pctype_shim.o $LINK -o $PYD /work/py/$v/libs/python$v.lib"
      ( cd core/magna/native && x86_64-w64-mingw32-clang++ $BASE $EXTRA -I/work/py/$v/include $UNITS \
          /tmp/win_pctype_shim.o $LINK -o /tmp/$PYD /work/py/$v/libs/python$v.lib )
      llvm-objdump -p /tmp/$PYD | grep "DLL Name" | sed "s/^ */  imports: /"
      if llvm-readobj --coff-imports /tmp/$PYD | grep -q "Symbol: __pctype_func"; then echo "__pctype_func still imported" >&2; exit 1; fi
      sha256sum /tmp/$PYD
      R=/tmp/whl$v
      mkdir -p $R && cp -a /tmp/bl/magna $R/ && cp /tmp/$PYD $R/magna/ && cp -a /tmp/meta/$DI $R/
      printf "Wheel-Version: 1.0\nGenerator: bc_cultivation build_wheel_win.sh (setuptools 80.9.0, wheel 0.45.1)\nRoot-Is-Purelib: false\nTag: cp$v-cp$v-win_amd64\n" > $R/$DI/WHEEL
      find $R -type d -exec chmod 755 {} + ; find $R -type f -exec chmod 644 {} +
      /tmp/v/bin/python -m wheel pack $R -d /work/out
    done
    chown -R '"$(id -u):$(id -g)"' /work/out
  ' 2>&1 | tee "$OUT/build.log"
ls -l "$OUT"/*.whl
sha256sum "$OUT"/*.whl
