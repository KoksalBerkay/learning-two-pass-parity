"""Exact stored-logit comparison over every reachable phase and label."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import json
import sys

def certify(rec):
    k = rec['k']
    masses = [1+row.index(max(row)) for row in rec['lexical']]
    pairs = set(zip(masses,rec['roles'],strict=True))
    live = {(0,0)}
    while True:
        extended = live | {((i+m)%12,(j+r)%k) for i,j in live for m,r in pairs}
        if extended==live:
            break
        live = extended
    logits = rec['logits']
    def gap(i,y):
        row = logits[i if rec['ordered'] else min(i%4,4-i%4)]
        return Fraction(row[y])-max(Fraction(x) for j,x in enumerate(row) if j!=y)
    margin = min(gap(i,y) for i,y in live)
    return len({i for i,y in live})==len(live),margin,live,pairs

if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'fits'
    groups = defaultdict(Counter)
    for f in sorted(root.glob('*-1.json')):
        rec = json.loads(f.read_text())
        other = json.loads(f.with_name(f.name.replace('-1.json','-0.json')).read_text())
        assert all(rec[t]==other[t] for t in ('seed','tape','roles','k'))
        for d in (rec,other):
            ok,gap,live,pairs = certify(d)
            name = ('original' if d['seed']>1000000 else 'fresh',d['k'],d['ordered'])
            groups[name][ok,'PASS' if gap>0 else 'FAIL' if gap<0 else 'TIE']+=1
            print(d['seed'],d['ordered'],ok,float(gap),len(live),sorted(pairs))
    assert len(groups)==8 and all(sum(g.values())==6 for g in groups.values())
    for name,g in sorted(groups.items()):
        print(name,dict(g))
