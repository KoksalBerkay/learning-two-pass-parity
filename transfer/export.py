"""Export exact winners of stored dyadic rows to a Lean finite certificate."""
from fractions import Fraction
from certify import layers, network, box
from math import gcd
from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parent

def winner(row):
    values = list(map(Fraction,row))
    assert values.count(max(values))==1
    return values.index(max(values))

def generate():
    paths = sorted((root/'fits').glob('*-1.json'))+sorted((root/'controls').glob('bits-*-0.json'))
    assert len(paths)==36
    paths.extend(sorted((root/"guarded").glob("*.json")))
    assert len(paths)==108
    paths.extend(p for p in sorted((root/"holdout").glob("left-*.json")) if json.loads(p.read_text())["k"]!=5)
    assert len(paths)==148
    lines = ['import Phase','open Phase','namespace Fitted','def data : List Record := [']
    for path in paths:
        d = json.loads(path.read_text())
        k = 12 if 'teacher' in d else d['k']
        target = d.get('teacher',list(range(k)))
        letters = list(zip([1+winner(row) for row in d['lexical']],d['roles'],strict=True))
        if 'layers' in d:
            params = layers(d)
            g = gcd(12,*(m for m,r in letters))
            letters = [(m//g,r) for m,r in letters]
            pred = []
            for i in range(12):
                scores = network(params,box(g*i%12,"0.02"))
                winners = [a for a,v in enumerate(scores)
                           if all((v-u).l>0 for b,u in enumerate(scores) if a!=b)]
                assert len(winners)==1
                pred.append(winners[0])
        else:
            pred = list(map(winner,d['logits']))
        c = next(s for s in range(k) if all(m*s%k==r for m,r in letters)
                 and all(target[i*s%k]==y for i,y in enumerate(pred)))
        lines.append(f"  ⟨{k}, {c}, {letters}, {target}, {pred}⟩, -- {d['seed']}")
    lines[-1] = lines[-1].replace('⟩,','⟩')
    lines.extend([']','','set_option maxHeartbeats 12000000 in',
                  'theorem allCorrect : ∀ d ∈ data, Correct d := by',
                  '  apply collectionSound','  decide +kernel','end Fitted',''])
    return '\n'.join(lines)

if __name__=='__main__':
    path = root.parent/'lean'/'Fitted.lean'
    text = generate()
    if '--write' in sys.argv:
        path.write_text(text)
    elif path.read_text()!=text:
        raise SystemExit('Stored Lean records differ from exact winners')
    print('148 phase decisions and mass tables matched')
