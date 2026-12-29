"""Decomposition of the discrete arms in Sections 6.2 and 6.3."""
from collections import Counter
from math import gcd, isfinite
from pathlib import Path
from zipfile import ZipFile
import json

def check(study, prefix, primary, suffix):
    root = 'two-pass-parity-cpu-evidence-v1/experiments/parity_learning/'
    records = json.loads(z.read(root + 'a4/' + study + '_challenge/certificates' + suffix + '.json'))
    paths = [p for p in z.namelist() if p.startswith(root+'a3/'+study+'_fresh/'+prefix) and p.endswith('.json')]
    counts, patterns, seen = {}, Counter(), set()
    for path in sorted(paths):
        arm, trial = Path(path).stem[len(prefix):].rsplit('_s',1)
        seed = trial.split('_')[0]
        assert (arm,seed) not in seen
        seen.add((arm,seed))
        data = json.loads(z.read(path))
        roles = [0,1] if prefix == 'bits_' else data['roles']
        rows = data['weights']['e'][:len(roles)]
        assert len(rows)==len(roles) and set(roles)=={0,1}
        assert all(len(row)==4 and all(map(isfinite,row)) for row in rows)
        masses = [1+row.index(max(row)) for row in rows]
        if arm.endswith("_frozen"): masses=data.get("frozen_masses",data["dev"]["codes"])
        assert masses==data['dev']['codes'][:len(roles)],(path,masses,data["dev"]["codes"])
        pairs = sorted(set(zip(masses,roles)))
        record = records[seed][arm]
        assert pairs==list(map(tuple,record['pairs']))
        g = gcd(4,*masses)
        compatible = g<4 and all((m//g)%2==r for m,r in pairs)
        passed = record['status']=='PASS'
        assert not passed or compatible
        counts.setdefault(arm,Counter())[compatible,record['status']]+=1
        if arm==primary:
            assert passed and record['lower_bound']>0
            patterns[tuple(pairs)]+=1
    assert len(paths)==(108 if prefix=='bits_' else 132)
    assert sum(patterns.values())==12
    print(study, 'primary (mass,role) sets', patterns)
    for arm,c in sorted(counts.items()):
        assert sum(c.values())==12
        print(arm, dict(c))

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    with ZipFile(Path(__file__).with_name('two-pass-parity-cpu-evidence-v1.zip')) as z:
        check('direct_binary','bits_','set8_iid_dp','_final')
        check('ordinary','ord_','set8_forward_dp','')
