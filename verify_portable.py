"""Cross-platform companion to the strict, bitwise Linux supplement replay."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
    raise SystemExit("Run without Python optimization")
ROOT = Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  VECLIB_MAXIMUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
import numpy as np


def run(folder, *cmd):
    subprocess.run(cmd, cwd=folder, check=True)


def read(path):
    return json.loads(path.read_text())


def stable(obj):
    if isinstance(obj, list):
        return [stable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: stable(v) for k,v in obj.items() if k not in {
            'cpu_sec','cpu_s','wall_s','cpu_seconds','wall_time',
            'cpu_seconds_including_complete_postfit_table_check'}}
    return obj


def replay(folder, script, output):
    path = folder/output
    expected = stable(read(path))
    path.unlink()
    run(folder, sys.executable, script)
    actual = stable(read(path))
    if output=='SHORT16_A4.json':
        gaps = []
        for a,b in zip(expected['all_trials'],actual['all_trials'],strict=True):
            assert b['ideal_real']['status']=='PASS'
            for n,x in a['finite_scores'].items():
                y = b['finite_scores'][n]
                left,right = x.pop('min_signed'),y.pop('min_signed')
                assert left>0 and right>0 and abs(left-right)<1e-10
                gaps.append(abs(left-right))
        assert len(gaps)==120
        print('Finite minimum logit max difference',max(gaps))
    assert actual==expected, output
    print(output,'passed')


def precision(folder):
    sys.path.insert(0,str(folder))
    import precision_controls as fp
    raw = read(folder/'PRECISION_RESULTS.json')
    assert tuple(raw['lengths'])==tuple(fp.LENS)
    gauges = {32:0.,64:0.}
    rows = samples = 0
    seen = set()
    for record, item in zip(raw['models'],fp.load(),strict=True):
        study,name,digest,seed,W,m,r = item
        assert (study,name,digest,seed)==tuple(record[k] for k in ('study','checkpoint','sha256','seed'))
        first = study not in seen
        seen.add(study)
        assert len(record['models'])==6
        for j,n in enumerate(fp.LENS):
            counts = [0,1,2,3,4,5,n//8-1,n//8,n//2-1,n//2,n//2+1,7*n//8,n-4,n-3,n-2,n-1]
            target = np.r_[np.repeat(counts,4),n*r]%2
            hashes = set()
            for kind,trials in record['models'].items():
                entry = trials[j]
                hashes.add(entry['panel_sha256'])
                z = np.array(entry['all_logits'])
                assert entry['n']==n and z.shape==target.shape and np.isfinite(z).all()
                assert entry['nonfinite_abstentions']==0 and np.all(z!=0)
                wrong = int(np.sum((z>0)!=target))
                assert wrong==entry['wrong']==entry['nonpositive_signed']
                rows += len(z)
            assert len(hashes)==1
            if first and n in (4096,65536):
                X,y,_ = fp.panel(study,seed,n,m,r)
                assert np.array_equal(y,target)
                assert hashlib.sha256(X.tobytes()+y.astype('u1').tobytes()).hexdigest() in hashes
                for dtype,bits,tol in [(np.float32,32,1e-5),(np.float64,64,1e-10)]:
                    graph = fp.Graphs(n,W,m,dtype)
                    for method in ['dense','centered','integer_sum']:
                        key = dtype.__name__+'_'+method
                        ref = np.array(record['models'][key][j]['all_logits'][:8])
                        obs = graph.forward(X[:8],method)
                        gap = float(np.max(np.abs(ref-obs)))
                        assert gap<tol and np.array_equal(np.sign(ref),np.sign(obs)),(key,gap)
                        gauges[bits] = max(gauges[bits],gap)
                        samples += len(obs)
    assert rows==136656 and samples==192
    print('Logged logits recounted', rows, 'replayed', samples, 'max absolute differences', gauges)


with TemporaryDirectory() as td:
    run(ROOT,sys.executable,'VERIFY_RELEASE.py')
    folders = []
    for kind in ('cpu-evidence','supplement'):
        archive = ROOT/f'two-pass-parity-{kind}-v1.zip'
        with ZipFile(archive) as z:
            z.extractall(td)
        base = Path(td)/archive.stem
        folders.append(base/'experiments')
    shutil.copytree(folders[1],folders[0],dirs_exist_ok=True)
    p = folders[0]/'parity_learning'
    a = p/'a4'
    os.environ['PYTHONPATH'] = str(a)
    for folder,source,lib in [('cat_dp','sumdp.c','libsumdp.so'),('mod3','sumdp3.c','libsumdp3.so')]:
        run(p/'a2'/folder,os.environ.get('CC','cc'),'-O2','-fPIC','-shared',source,'-o',lib)
    run(a,'sh','build_audit_ordinary.sh')
    for name in ('short16_a4','mod3_a4'):
        replay(a/'extra_controls',name+'.py',name.upper()+'.json')
    extra = p/'a5'/'authorized_supplement'
    replay(extra,'mod3_symbolic_control.py','MOD3_SYMBOLIC_RESULTS.json')
    precision(extra)
