#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 1 ]]; then
    echo "Usage: bash verify.sh [path/to/PIVOT2-Evidence.zip]" >&2
    exit 2
fi
if [[ $# == 1 ]]; then
    archive="$1"
    [[ "$archive" == /* ]] || archive="$PWD/$archive"
fi
cd -- "$(dirname -- "$0")"
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
export LEAN_PATH="$build"
lean --version
lean -DwarningAsError=true -o "$build/Assignment.olean" Assignment.lean
lean -DwarningAsError=true -o "$build/Certificate.olean" Certificate.lean
lean -DwarningAsError=true Axioms.lean
echo "Kernel checks passed."
if [[ $# == 1 ]]; then
    python3 -I -B export_bits.py "$archive" "$build/records"
    lean -DwarningAsError=true --run Audit.lean "$build/records"
else
    echo "No archive supplied. Empirical linkage was not tested."
fi
