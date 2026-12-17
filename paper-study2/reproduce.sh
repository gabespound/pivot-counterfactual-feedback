#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 2 || ( -n "${2:-}" && "${2:-}" != --full ) ]]; then
    echo "Usage: bash reproduce.sh [path/to/PIVOT2-Evidence.zip] [--full]" >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "$0")" && pwd)"
input="$(realpath -- "${1:-$root/PIVOT2-Evidence.zip}")"
cd "$root"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
expected=f62ab1955f85b73b47cd8d775d36f56a9674a467cd59a357cb2cc8af9b42eaa5
actual="$(sha256sum < "$input" | cut -d' ' -f1)"
if [[ "$actual" != "$expected" ]]; then
  echo "Wrong ZIP. Use the unmodified public PIVOT2-Evidence.zip release asset." >&2
  exit 1
fi
python3 -I -B replication/check_primary.py "$input" | tee "$work/check_primary.txt"
python3 -I -B replication/pivot_audit.py "$input" > "$work/audit.json"
python3 -I -B replication/secondary.py "$input" > "$work/secondary.json"
if [[ "${2:-}" == --full ]]; then
  python3 -I -B -m zipfile -e "$input" "$work/evidence"
  (cd "$work/evidence"
   bash run.sh verify "$input"
   bash run.sh replay study2
   python3 -I -B "$root/study/tools/audit_original.py" earlier/PIVOT-study-results.zip earlier/PIVOT-pilot-results.zip > "$work/prior.json")
fi
python3 -I -B - "$work" <<'PY'
from pathlib import Path
import json, math, sys
def compare(a,b,label):
    if type(a) is dict and type(b) is dict and set(a)==set(b):
        for k in a: compare(a[k],b[k],label+'/'+k)
    elif type(a) is list and type(b) is list and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f'{label}/{i}')
    elif type(a) in (int,float) and type(b) in (int,float):
        if a!=b and not math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-12):raise ValueError(label)
    elif a!=b:raise ValueError(label)
for p in sorted(Path(sys.argv[1]).glob('*.json')):
    compare(json.loads(p.read_text()),json.loads((Path('stats')/p.name).read_text()),p.name)
    print('PASS',p.name)
PY
echo 'CPU checks passed. To include Lean 4.19.0, run bash formal/verify.sh with the evidence path.'
