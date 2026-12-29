"""Independent state closure with signed interval decisions on the new panel."""
from collections import Counter
from pathlib import Path
import json
import sys
from certify import audit, layers, network, box
from queries import primitive

def witness(d):
    # Shortest state search. Any residue can be extended by 12 identical letters
    # for cyclic or colored tasks with period dividing 12.
    t = d.get('teacher',list(range(d['k'])))
    letters = [(1+row.index(max(row)),r) for row,r in zip(d['lexical'],d['roles'],strict=True)]
    states = {(0,0):[]}
    params = layers(d)
    for n in range(1,41):
        states = {((i+m)%12,(j+r)%len(t)):w+[a] for (i,j),w in states.items()
                  for a,(m,r) in enumerate(letters)}
        if n<3:
            continue
        for (i,j),w in sorted(states.items()):
            logits = network(params,box(i,'0.0002'))
            if any((logits[t[j]]-v).u<0 for v in logits):
                return w
    return None


if __name__=='__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'holdout'
    results = Counter()
    patterns = Counter()
    files = sorted(folder.glob('left-*.json'))
    assert len(files)==48
    for p in files:
        d = json.loads(p.read_text())
        task = len(d['teacher']) if 'teacher' in d else d['k']
        status,gap,_ = audit(d,'0.02')
        example = None
        if status!='PASS':
            example = witness(d)
            if example:
                status = 'FAIL'
        if task==12:
            masses = [1+v.index(max(v)) for v in d['lexical']]
            t = d['teacher']
            period = next(j for j in range(1,13) if t[j:]+t[:j]==t)
            patterns[period,masses==d['roles']]+=1
        results[task,status]+=1
        print(p.name,task,status,gap,example)
    print(results,patterns)
