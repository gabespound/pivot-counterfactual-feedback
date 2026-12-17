#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ${1:-} == study2 ]]; then
    shift
    if [[ ! -f paper-study2/study/run.sh ]]; then
        echo 'Use the full repository for Study 2. This copy contains Study 1 only.' >&2
        exit 2
    fi
    exec bash paper-study2/study/run.sh "$@"
fi
umask 077
mkdir -p .local/tmp
export TMPDIR="$PWD/.local/tmp"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
if [[ $# == 0 ]]; then set -- plan; fi
exec python3 -u run.py "$@"
