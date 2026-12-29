"""Ordered raw and log-coordinate readers, paired on both ternary panels."""
from train import cases, fit, kernel
from check_controls import check_raw
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as tmp:
        dp = kernel(Path(tmp))
        for k,seed,roles,tape in cases():
            if k!=3:
                continue
            for mode in ('raw','log'):
                path = root/f'{mode}-{seed}.json'
                if not path.exists():
                    d = fit(dp,3,seed,roles,True,raw=mode)
                    d['log'] = mode=='log'
                    part = path.with_suffix('.tmp')
                    part.write_text(json.dumps(d,sort_keys=True)+'\n')
                    part.replace(path)
                d = json.loads(path.read_text())
                if tape:
                    assert d['tape']==tape
                    if mode=='raw':
                        frozen = Path(__file__).parent/'controls'/path.name
                        assert d==dict(json.loads(frozen.read_text()),log=False)
                print(mode,check_raw(d),flush=True)
