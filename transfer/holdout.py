"""One left guard. All fixed seeds evaluated at the last update."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from train import fit,kernel
import numpy as np

def tasks():
    for k in (2,3,4,5,12):
        for i in range(16 if k==12 else 8):
            seed = 910000+100*k+i
            rng = np.random.default_rng(2700000+seed)
            if k==12:
                yield seed,2,1+rng.permutation(16)%4,rng.permutation(12)%2
            else:
                yield seed,k,rng.permutation(16)%k,None


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        dp = kernel(Path(tmp))
        for seed,k,r,t in tasks():
            path = out/f'left-{seed}.json'
            if path.exists():
                continue
            d = fit(dp,k,seed,r,True,teacher=t,raw='left')
            if t is not None:
                d['teacher'] = t.tolist()
            d['mode'] = 'left'
            part = path.with_suffix('.tmp')
            part.write_text(json.dumps(d,sort_keys=True)+'\n')
            part.replace(path)
            print(path.name,flush=True)
