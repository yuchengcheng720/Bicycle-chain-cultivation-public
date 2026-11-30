#!/bin/bash
# Produce a patched magna source tree: upstream itpyi/magna 5684747 + the patches listed in SERIES,
# applied in order.
#
# usage: prepare_source.sh [-u <stage>] <upstream> <dest_dir>
#   -u <stage>  stop after this stage (inclusive); default v5 = the full series (the GPU-chain core).
#               -u selmany1 gives the tree the vendored wheel is built from;
#               -u selmany3 stops after the three selmany patches.
#   <upstream>: git checkout at 56847478c840395735146ef1e1ccdc3d8aedc10f (must be clean), an unpacked
#               tree, or a .tar.gz (e.g. the vendored magna-5684747-src.tar.gz).
#   <dest_dir>: must not exist; receives the patched tree. The upstream input is never modified.
# Before patching, upstream_files.sha256 and every patch fingerprint in SERIES are verified; a missing
# file or a mismatching fingerprint aborts the run (nothing is skipped silently). The applied series is
# recorded in <dest_dir>/.bc_patch_series (build_native.sh copies it into BUILD_INFO.txt).
set -euo pipefail
UPSTREAM_COMMIT=56847478c840395735146ef1e1ccdc3d8aedc10f
HERE=$(cd "$(dirname "$0")" && pwd)
UPTO=v5
while getopts "u:" o; do case $o in u) UPTO=$OPTARG;; *) exit 2;; esac; done
shift $((OPTIND - 1))
[ $# -eq 2 ] || { echo "usage: $0 [-u stage] <upstream> <dest_dir>" >&2; exit 2; }
SRC=$1; DEST=$2
grep -v '^#' "$HERE/SERIES" | awk 'NF{print $2}' | grep -qx "$UPTO" || { echo "unknown stage $UPTO (see SERIES)" >&2; exit 2; }
[ ! -e "$DEST" ] || { echo "$DEST exists" >&2; exit 1; }

# Verify the patches are present and match their fingerprints before touching the destination.
PLAN=()
while read -r file stage kind anchor _; do
  [ -n "$file" ] || continue
  p="$HERE/$file"
  [ -f "$p" ] || { echo "missing patch $file (stage $stage; see SERIES)" >&2; exit 3; }
  case $kind in
    md5)    got=$(md5sum "$p" | cut -d' ' -f1) ;;
    sha256) got=$(sha256sum "$p" | cut -d' ' -f1) ;;
    *)      got="" ;;
  esac
  if [ -n "$got" ]; then
    case $got in "$anchor"*) ;; *) echo "patch $file $kind=$got does not match anchor $anchor" >&2; exit 1;; esac
  else
    echo "note: $file anchor '$anchor' (type unverified) md5=$(md5sum "$p" | cut -d' ' -f1)"
  fi
  PLAN+=("$file")
  [ "$stage" != "$UPTO" ] || break
done < <(grep -v '^#' "$HERE/SERIES")

mkdir -p "$DEST"
if [ -f "$SRC" ]; then
  tar xzf "$SRC" -C "$DEST" --strip-components=1
else
  if [ -d "$SRC/.git" ]; then
    got=$(git -C "$SRC" rev-parse HEAD)
    [ "$got" = "$UPSTREAM_COMMIT" ] || { echo "upstream checkout is at $got, expected $UPSTREAM_COMMIT" >&2; exit 1; }
    [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || { echo "upstream checkout is dirty" >&2; exit 1; }
  fi
  rsync -a --exclude .git --exclude build --exclude '*.egg-info' --exclude __pycache__ --exclude '*.so' "$SRC/" "$DEST/"
fi
( cd "$DEST" && sha256sum --quiet -c "$HERE/upstream_files.sha256" )
for file in "${PLAN[@]}"; do
  ( cd "$DEST" && patch -p1 --no-backup-if-mismatch --quiet < "$HERE/$file" )
  if [ "$file" = "magna-5684747-bc.selmany1.diff" ]; then
    cmp -s "$DEST/core/magna/native/bindings/sample_selected_many.hpp" "$HERE/sample_selected_many.hpp" \
      || { echo "patched sample_selected_many.hpp differs from vendored copy" >&2; exit 1; }
    grep -q '"sample_selected_many", sample_selected_many' "$DEST/core/magna/native/bindings/bindings.cpp"
    grep -q '#include "sample_selected_many.hpp"' "$DEST/core/magna/native/bindings/file_execution_bindings.hpp"
  fi
  echo "applied $file"
done
printf '%s\n' "${PLAN[@]}" > "$DEST/.bc_patch_series"
echo "patched source ready: $DEST (series up to $UPTO)"
