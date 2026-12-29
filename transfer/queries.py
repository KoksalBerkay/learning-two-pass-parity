"""Exact membership-query baseline, evaluated on the twelve hidden bit tasks."""
from pathlib import Path
import json


def primitive(row):
    return all(row!=row[i:]+row[:i] for i in range(1,12))


def learn(ask):
    for anchor in range(16):
        row = [None]*12
        for n in range(3,15):
            row[n%12] = ask([anchor]*n)
        if primitive(row):
            break
    else:
        raise ValueError('No full-period trace')
    masses = []
    for x in range(16):
        if x==anchor:
            masses.append(1)
            continue
        options = [1,2,3,4]
        while len(options)>1:
            j = next(j for j in range(2,14) if row[(j+options[0])%12]!=row[(j+options[1])%12])
            bit = ask([anchor]*j+[x])
            options = [m for m in options if row[(j+m)%12]==bit]
        masses.append(options[0])
    return masses,row


if __name__=='__main__':
    counts = []
    for path in sorted((Path(__file__).parent/'controls').glob('bits-*-0.json')):
        d = json.loads(path.read_text())
        queries = {}
        def oracle(w):
            assert 3<=len(w)<=14
            result = d['teacher'][sum(d['roles'][i] for i in w)%12]
            queries[tuple(w)] = result
            return result
        assert learn(oracle)==(d['roles'],d['teacher'])
        counts.append(len(queries))
    assert len(counts)==12
    print('Distinct queried words',counts)
