#!/usr/bin/env bash
# Full fresh replay. Never mutate the archived JSON or raw draws.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=$(cd "$(dirname "$0")" && pwd)
if [ "$#" -gt 0 ]; then mkdir "$1"; out=$(cd "$1" && pwd); else out=$(mktemp -d); fi
printf 'Replay directory %s\n' "$out"
cd "$root"
cp ./*.py "$out/"
cp -r tests "$out/"
mkdir "$out/results"
cd "$out"
python -m unittest discover -s tests -v
python independent_audit.py > results/chain_audit.json
python audit_joint.py > results/joint_audit.json
python experiment.py
python baseline_check.py
python evidence.py
python verify_evidence.py > results/verify_evidence.json
python local_law.py
python - "$root" <<'PY'
from pathlib import Path
import numpy as np, json,sys
def check(a,b,path):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:check(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):check(x,y,path+'/'+str(i))
    elif isinstance(a,float):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9,err_msg=path)
    else:assert a==b,(a,b,path)
files=list((Path(sys.argv[1])/'results').glob('*.json'))
assert len(files)>=10
for f in sorted(files):
    check(json.loads(f.read_text()),json.loads((Path('results')/f.name).read_text()),f.name)
    print('PASS',f.name)
PY
printf 'Verified all numerical summaries in %s/results\n' "$out"
