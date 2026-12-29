"""Numerical implementation of the ordered phase rule and a finite regression test."""
import math


def decode(r,z):
    """Only the two attention outputs are arguments. Bucket zero means i divisible by 3."""
    t = math.exp(-6*r)
    a,b,_ = sorted(range(3),key=lambda j:-z[j])
    peak = z[a]
    if peak > 1-(t*t/(1+3*t*t)+t**3/(1-t))/2:
        return 3
    if peak > (1-3*t*t+1-t*(1-t))/2:
        return 4*a
    left = a if b==(a+1)%3 else b
    if peak < ((1+t)/2+1-t)/2:
        return 4*left+2
    return 4*left+(1 if a==left else 3)


def attend(masses):
    """Reference two-scan implementation in floating point."""
    n = len(masses)
    alpha = [math.exp(math.log(m)) for m in masses]
    r = math.fsum(a/m for a,m in zip(alpha,masses))/math.fsum(alpha)
    score = [-12*r*i*i+6*n*i for i in range(1,n+1)]
    top = max(score)
    w = [math.exp(v-top) for v in score]
    return r,[math.fsum(w[(j-1)%3::3])/math.fsum(w) for j in range(3)]


if __name__=='__main__':
    count = 0
    for n in range(3,121):
        for s in range(n,4*n+1):
            q,u = divmod(s-n,3)
            masses = [4]*q+([u+1] if u else [])+[1]*(n-q-int(u>0))
            assert decode(*attend(masses))==s%12,(n,s)
            count += 1
    print(count,'two-scan phase examples passed')
