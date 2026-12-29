"""Paired controls. Pass a new output directory to retrain."""
from train import cases, fit, kernel
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np


def run(dp,out):
    def save(path,obj):
        part = path.with_suffix('.tmp')
        part.write_text(json.dumps(obj,sort_keys=True)+'\n')
        part.replace(path)
        print(path,flush=True)
    for k,seed,roles,tape in cases():
        if not tape:
            continue
        f = out/f'raw-{seed}.json'
        if not f.exists():
            d = fit(dp,k,seed,roles,True,raw=True)
            assert d['tape']==tape
            save(f,d)
    for seed in range(850000,850012):
        rng = np.random.default_rng(seed+850000)
        masses = 1+rng.permutation(16)%4
        teacher = rng.permutation(12)%2
        for noise in (False,True):
            f = out/f'bits-{seed}-{int(noise)}.json'
            if not f.exists():
                d = fit(dp,2,seed,masses,True,teacher,noise)
                d.update(teacher=teacher.tolist(),noise=noise)
                save(f,d)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        run(kernel(Path(tmp)),out)
