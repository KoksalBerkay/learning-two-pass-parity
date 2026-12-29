"""Outward Decimal verification for ordered tanh readers. No NumPy dependency."""
from collections import defaultdict
from decimal import Context, Decimal as D, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
import json
import sys

lo = Context(prec=45,rounding=ROUND_FLOOR)
hi = Context(prec=45,rounding=ROUND_CEILING)
near = Context(prec=45)


class I:
    def __init__(self,a,b=None):
        self.l = D(a)
        self.u = self.l if b is None else D(b)
        assert self.l.is_finite() and self.u.is_finite() and self.l<=self.u

    def __add__(self,y):
        return I(lo.add(self.l,y.l),hi.add(self.u,y.u))

    def __sub__(self,y):
        return I(lo.subtract(self.l,y.u),hi.subtract(self.u,y.l))

    def __mul__(self,y):
        pairs = [(x,z) for x in (self.l,self.u) for z in (y.l,y.u)]
        return I(min(lo.multiply(x,z) for x,z in pairs),max(hi.multiply(x,z) for x,z in pairs))

    def __truediv__(self,y):
        assert y.l>0
        return self*I(lo.divide(1,y.u),hi.divide(1,y.l))

    def exp(self):
        return I(lo.next_minus(near.exp(self.l)),hi.next_plus(near.exp(self.u)))

    def log(self):
        assert self.l>0
        return I(lo.next_minus(near.ln(self.l)),hi.next_plus(near.ln(self.u)))

    def tanh(self):
        return I(1)-I(2)/(I(1)+(self*I(2)).exp())


def layers(d):
    A,b,B,c = d['layers']
    return [[I(x) for x in row] for row in A],list(map(I,b)),[[I(x) for x in row] for row in B],list(map(I,c))


def network(params,x):
    A,b,B,c = params
    def affine(x,M,b):
        assert len(x)==len(M) and all(len(row)==len(b) for row in M)
        return [sum((u*row[j] for u,row in zip(x,M)),bias) for j,bias in enumerate(b)]
    h = [u.tanh() for u in affine(x,A,b)]
    return affine(h,B,c)


def box(i,radius):
    # Four offsets, in coordinates starting at floor(center) mod 3.
    base = [(1,-1,-1),(1,0,-1),(1,1,-1),(0,1,-1)][i%4]
    eps = I(radius)
    return [I((I(v)-eps).l,(I(v)+eps).u) for v in (base[(j-i//4)%3] for j in range(3))]


def map_pairs(d):
    pairs = set()
    for row,r in zip(d['lexical'],d['roles'],strict=True):
        assert len(row)==4 and all(D(x).is_finite() for x in row)
        pairs.add((1+row.index(max(row)),r))
    return pairs


def closure(pairs,k):
    live = {(0,0)}
    while True:
        after = live | {((i+m)%12,(j+r)%k) for i,j in live for m,r in pairs}
        if live==after:
            return live
        live = after


def audit(d,radius="0.0002"):
    t = d.get('teacher',list(range(d['k'])))
    pairs = map_pairs(d)
    params = layers(d)
    out = [network(params,box(i,radius)) for i in range(12)]
    def gaps(i,y):
        return [out[i][t[y]]-v for j,v in enumerate(out[i]) if j!=t[y]]
    normal = min(g.l for i,y in closure(pairs,len(t)) for g in gaps(i,y))
    # At n=S=3 without guards the profile is within the integer-at-1 box.
    edge = []
    if d['mode']=='relative':
        roles = {r for m,r in pairs if m==1}
        edge = [g for a in roles for b in roles for c in roles
                for g in gaps(4,(a+b+c)%len(t))]
    floor = min([normal]+[g.l for g in edge])
    status = 'PASS' if floor>0 else 'FAIL_EDGE' if any(g.u<0 for g in edge) else 'UNKNOWN'
    return status,normal,floor


def screen(d):
    # An actual exact negative margin at a reachable (n,S,y) refutes the model.
    pairs = map_pairs(d)
    states = {(0,0)}
    params = layers(d)
    for n in range(1,41):
        states = {(s+m,(y+r)%3) for s,y in states for m,r in pairs}
        if n<3:
            continue
        for s,y in sorted(states):
            r = I(n)/I(s)
            w = [(r*I(-12*(4*i-s)**2)/I(16)).exp() for i in range(1,n+1)]
            z = [sum(w[(j-1)%3::3],I(0))/sum(w,I(0)) for j in range(3)]
            x = [v.log()/(I(12)*r) if d['log'] else I(3)*v-I(1) for v in z]
            scores = network(params,x+[I(2)*(r-I(.60))])
            gap = min((scores[y]-a).u for a in scores)
            if gap<0:
                return n,s,y,gap
    raise ValueError('No witness through length 40')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    groups = defaultdict(list)
    files = sorted((root/'guarded').glob('*.json'))
    assert len(files)==72
    for path in files:
        d = json.loads(path.read_text())
        status,normal,bound = audit(d)
        task = 'pattern' if 'teacher' in d else 'old3' if d['seed']>1000000 else str(d['k'])
        groups[d['mode'],task,status].append((normal,bound))
        print(path.name,status,normal,bound)
    for key,vals in sorted(groups.items()):
        print('SUMMARY',key,len(vals),*[min(col) for col in zip(*vals)])
    bounds = [audit(json.loads(p.read_text()),"0.02")[1] for p in files]
    print("Left guard only with frozen weights, radius 0.02:",sum(v>0 for v in bounds),min(bounds))
    files = sorted((root/'neural').glob('*.json'))
    assert len(files)==24
    for path in files:
        print('WITNESS',path.name,*screen(json.loads(path.read_text())))
