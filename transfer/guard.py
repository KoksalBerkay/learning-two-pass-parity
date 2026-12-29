"""Matched boundary tests with a continuous reader on ordered relative log coordinates."""
from train import cases, fit, kernel
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np


def tasks():
    for k,seed,r,_ in cases():
        yield k,seed,r,None,'fits',str(seed)+'-1.json'
    for seed in range(850000,850012):
        rng = np.random.default_rng(seed+850000)
        yield 2,seed,1+rng.permutation(16)%4,rng.permutation(12)%2,'controls',f'bits-{seed}-0.json'


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        dp = kernel(Path(tmp))
        for k,seed,r,teacher,folder,name in tasks():
            for mode in ('guard','relative'):
                path = out/f'{mode}-{seed}.json'
                if path.exists():
                    continue
                d = fit(dp,k,seed,r,True,teacher=teacher,raw=mode)
                if teacher is not None:
                    d['teacher'] = teacher.tolist()
                d['mode'] = mode
                assert d['tape']==json.loads((Path(__file__).parent/folder/name).read_text())['tape']
                part = path.with_suffix('.tmp')
                part.write_text(json.dumps(d,sort_keys=True)+'\n')
                part.replace(path)
                print(path,flush=True)
