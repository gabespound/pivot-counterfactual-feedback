#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
mkdir -p .local/tmp
export TMPDIR="$PWD/.local/tmp"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
if [[ $# == 0 ]]; then set -- all; fi
exec python3 -u run.py "$@"
