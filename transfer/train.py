"""Fit ordered and folded phase readers on matched terminal-label tapes."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.special import softmax, log_softmax

ROOT = Path(__file__).resolve().parents[1]
source = ROOT/'two-pass-parity-supplement-v1.zip'
prefix = source.stem+'/experiments/parity_learning/'


def cases():
    with ZipFile(source) as z:
        old = json.loads(z.read(prefix+'a4/extra_controls/MOD3_TRAIN.json'))
        for i,item in enumerate(old['cases']):
            seed = item['seed']
            fit = json.loads(z.read(prefix+f'a3/mod3_fresh/mod3_{i}_s{seed}.json'))
            yield 3,seed,np.array(item['roles']),fit['audit_tape_sha256']
    for k in (2,3,4):
        for seed in range(720000+100*k,720006+100*k):
            yield k,seed,np.random.default_rng(800000+seed).permutation(16)%k,None


def kernel(directory):
    # Only the label-array stride and bounds change in the archived DP.
    with ZipFile(source) as z:
        src = z.read(prefix+'a2/mod3/sumdp3.c').decode()
    src = src.replace('int sumdp3(int B','int sumdp3(int K,int B')
    src = src.replace('y[ex]>=3','y[ex]>=K').replace('memset(dist,0,3*','memset(dist,0,K*')
    c = directory/'dp.c'
    c.write_text(src)
    lib = directory/'dp.so'
    subprocess.run([os.environ.get('CC','cc'),'-O2','-fPIC','-shared',c,'-o',lib],check=True)
    fn = C.CDLL(str(lib)).sumdp3
    arr = np.ctypeslib.ndpointer
    fn.argtypes = [C.c_int]*4+[arr(np.int32,flags='C_CONTIGUOUS')]*2+[arr(np.float64,flags='C_CONTIGUOUS')]*4
    fn.restype = C.c_int
    return fn


def draw(t,n,rng):
    size = (3,4,8,16)[t//375]
    pool = np.argsort(rng.random((40,16)),axis=1,kind='stable')[:,:size]
    return np.take_along_axis(pool,rng.integers(0,size,(40,n)),axis=1)


def fold(s):
    return np.minimum(s%4,4-s%4)


def fit(dp,k,seed,roles,ordered,teacher=None,noise=False,raw=False):
    init = np.random.default_rng(seed)
    init.uniform(-2,2,32)
    init.normal(size=48)
    e = init.normal(0,.05,(16,4))
    logits = np.random.default_rng(550001+seed).normal(0,.2,(12,k))
    if not ordered:
        logits = logits[:3].copy()
    weights = (e,logits)
    labels = np.random.default_rng(1700000+seed)
    if raw:
        rng = np.random.default_rng(550000+seed)
        A,b,B,c = rng.normal(0,.6,(4,48)),np.zeros(48),rng.normal(0,.2,(48,k)),np.zeros(k)
        weights = (e,A,b,B,c)
        relative = raw in ('relative','guard','left')
        if relative:
            A = A[:3].copy()
            weights = (e,A,b,B,c)
        features = {}
        for n in range(3,41):
            s = np.arange(n,4*n+1)
            i = np.arange(0,n+2) if raw=="guard" else np.arange(0 if raw=="left" else 1,n+1)
            att = softmax(-12*(n/s[:,None])*(i-s[:,None]/4)**2,axis=1)
            z = att @ np.eye(3)[i%3]
            coords = np.log(z)/(12*(n/s)[:,None]) if raw=="log" else 3*z-1
            if relative:
                gap = np.log(z.max(axis=1,keepdims=True)/z)/(12*(n/s)[:,None])
                features[n] = 1-2*np.minimum(gap,1)
            else:
                features[n] = np.column_stack([coords,2*(n/s-.6)])
    m,v = [[np.zeros_like(w) for w in weights] for _ in range(2)]
    lengths = np.random.default_rng(311000+seed)
    words = np.random.default_rng(313000+seed)
    tape = hashlib.sha256()
    for t in range(1500):
        n = int(lengths.integers(3,41))
        x = draw(t,n,words)
        y = (roles[x].sum(1)%k).astype(np.int32)
        if teacher is not None:
            y = teacher[roles[x].sum(1)%12].astype(np.int32)
            if noise:
                y = labels.integers(0,2,40,dtype=np.int32)
        tape.update(n.to_bytes(2,'little')+x.astype('u1').tobytes()+y.astype('u1').tobytes())
        counts = np.bincount((x+16*np.arange(40)[:,None]).ravel(),minlength=640).astype(np.int32)
        s = np.arange(n,4*n+1)
        idx = s%12 if ordered else fold(s)
        p = softmax(e,axis=1)
        if raw:
            X = features[n]
            h = np.tanh(X@A+b)
            scores = h@B+c
        else:
            scores = logits[idx]
        loss = np.ascontiguousarray(-log_softmax(scores,axis=1).T)
        d,g = np.zeros_like(loss),np.zeros_like(e)
        assert dp(k,40,16,n,counts,y,p,loss,d,g)==0
        assert abs(d.sum()-40)<1e-8
        if raw:
            dl = d.sum(0)[:,None]*softmax(scores,axis=1)-d.T
            dh = (dl@B.T)*(1-h*h)
            grads = (X.T@dh,dh.sum(0),h.T@dl,dl.sum(0))
        else:
            joint = np.zeros_like(logits)
            np.add.at(joint,idx,d.T)
            grads = (joint.sum(1,keepdims=True)*softmax(logits,axis=1)-joint,)
        ge = p*(g-(p*g).sum(1,keepdims=True))
        for j,grad in enumerate((ge,*grads)):
            grad = grad/40
            m[j] = .9*m[j]+.1*grad
            v[j] = .999*v[j]+.001*grad**2
            weights[j][:] -= .01*(m[j]/(1-.9**(t+1)))/(np.sqrt(v[j]/(1-.999**(t+1)))+1e-8)
    assert all(np.isfinite(w).all() for w in weights)
    if raw:
        return dict(k=k,seed=seed,roles=roles.tolist(),tape=tape.hexdigest(),
                    lexical=e.tolist(),layers=[w.tolist() for w in weights[1:]])
    return dict(k=k,seed=seed,roles=roles.tolist(),ordered=ordered,tape=tape.hexdigest(),
                lexical=e.tolist(),logits=logits.tolist())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        dp = kernel(Path(tmp))
        for k,seed,roles,expected in cases():
            for ordered in (True,False):
                path = out/f'{seed}-{int(ordered)}.json'
                if path.exists():
                    continue
                rec = fit(dp,k,seed,roles,ordered)
                if expected:
                    assert rec['tape']==expected
                part = path.with_suffix('.tmp')
                part.write_text(json.dumps(rec,sort_keys=True)+'\n')
                part.replace(path)
                print(path,flush=True)
