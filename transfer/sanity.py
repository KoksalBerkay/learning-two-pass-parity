"""Enumeration test for the K-way DP and independent finite two-scan evaluation."""
from train import kernel
from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
import json
import numpy as np
from scipy.special import softmax

root = Path(__file__).parent
rng = np.random.default_rng(499234)
with TemporaryDirectory() as tmp:
    dp = kernel(Path(tmp))
    for k in (2,3,4,5):
        n = 9
        ct = np.array([[3,0,6,0],[0,4,3,2],[1,2,3,3],[9,0,0,0]],np.int32)
        y = np.arange(4,dtype=np.int32)%k
        if k == 5:
            y[-1] = 4
        p = softmax(rng.normal(size=(4,4)),axis=1)
        loss = rng.normal(size=(k,3*n+1))
        d,g = np.zeros_like(loss),np.zeros_like(p)
        assert dp(k,4,4,n,ct,y,p,loss,d,g)==0
        expected,grad = np.zeros_like(d),np.zeros_like(g)
        for code in itertools.product(range(4),repeat=4):
            j = ct@np.array(code)
            w = p[np.arange(4),code].prod()
            np.add.at(expected,(y,j),w)
            grad += w*loss[y,j].sum()*(np.eye(4)[list(code)]-p)
        err = max(abs(expected-d).max(),abs(grad-p*(g-(p*g).sum(1,keepdims=True))).max())
        print(k,'max error',err)
        assert err<1e-11


def forward(d,x):
    m = np.argmax(d['lexical'],axis=1)+1
    u = m[x]
    r = np.sum(softmax(np.log(u),axis=1)/u,axis=1)
    n = x.shape[1]
    i = np.arange(n+1)
    p = softmax(-12*r[:,None]*i**2+6*n*i,axis=1)
    z = np.stack([p[:,j::3].sum(1) for j in range(3)],axis=1)
    v = 1-2*np.minimum(1,np.log(z.max(1,keepdims=True)/z)/(12*r[:,None]))
    A,b,B,c = map(np.array,d['layers'])
    h = np.tanh(np.einsum('ij,ja->ia',v,A)+b)
    scores = np.einsum('ij,ja->ia',h,B)+c
    assert np.isfinite(scores).all()
    return scores


count = 0
for path in sorted((root/'guarded').glob('*.json')):
    d = json.loads(path.read_text())
    t = np.array(d.get('teacher',list(range(d['k']))))
    for n in (3,4,5,13,40,223,896,3584):
        x = np.vstack([np.repeat(np.arange(16)[:,None],n,axis=1),rng.integers(0,16,(16,n))])
        y = t[np.array(d['roles'])[x].sum(1)%len(t)]
        scores = forward(d,x)
        selected = scores[np.arange(len(y)),y].copy()
        scores[np.arange(len(y)),y] = -np.inf
        assert np.all(selected>scores.max(1))
        count += len(y)
assert count==18432
print(count,'left-guard predictions correct')
