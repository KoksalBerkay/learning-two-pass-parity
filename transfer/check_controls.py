"""Full orbit check for hidden bit patterns and finite screen of raw readers."""
from fractions import Fraction
from pathlib import Path
import json
import sys
import numpy as np


def check_bits(d):
    m = np.argmax(d['lexical'],axis=1)+1
    pairs = set(zip(m,d['roles'],strict=True))
    states = {(0,0)}
    while True:
        more = states|{((a+x)%12,(b+y)%12) for a,b in states for x,y in pairs}
        if more==states:
            break
        states = more
    t = d['teacher']
    period = next(i for i in range(1,13) if t==t[i:]+t[:i])
    reflected = any(all(t[j]==t[(i-j)%12] for j in range(12)) for i in range(12))
    def gap(a,b):
        z = d['logits'][a]
        return Fraction(z[t[b]])-Fraction(z[1-t[b]])
    margin = min(gap(a,b) for a,b in states)
    print('bits',d['seed'],int(d['noise']),''.join(map(str,t)),period,reflected,len(states),float(margin))
    return margin>0


def check_raw(d):
    A,b,B,c = map(np.array,d['layers'])
    m = np.argmax(d['lexical'],axis=1)+1
    pairs = set(zip(m,d['roles'],strict=True))
    states = {(0,0)}
    worst = float('inf')
    for n in range(1,41):
        states = {(a+x,(y+z)%3) for a,y in states for x,z in pairs}
        if n<3:
            continue
        s,y = np.array(sorted(states)).T
        i = np.arange(1,n+1)
        r = n/s
        w = np.exp(-12*r[:,None]*(i-s[:,None]/4)**2)
        z = (w/w.sum(1,keepdims=True))@np.eye(3)[i%3]
        coords = np.log(z)/(12*r[:,None]) if d.get("log") else 3*z-1
        X = np.column_stack((coords,2*(r-.6)))
        scores = np.tanh(X@A+b)@B+c
        assert np.isfinite(scores).all()
        true = scores[np.arange(len(y)),y].copy()
        scores[np.arange(len(y)),y] = -np.inf
        worst = min(worst,float((true-scores.max(1)).min()))
        if n==3:
            collision = len(set(s))<len(s)
    print('raw',d['seed'],'n=3 collision',collision,'min numeric gap',worst)
    return worst>0


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'controls'
    for pattern,size,fn in [('raw-*',6,check_raw),('bits-*-0',12,check_bits),('bits-*-1',12,check_bits)]:
        files = sorted(root.glob(pattern+'.json'))
        assert len(files)==size
        print(pattern,sum(fn(json.loads(f.read_text())) for f in files), '/', size)
