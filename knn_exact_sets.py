"""Exact arbitrary-real weighted KNN Shapley by nearest-subset enumeration.

This is the known O(N^K)-type comparator, not a new algorithm. It uses the
fixed-neighbor-set decomposition and works only at modest K.
"""
from itertools import combinations
import math
import numpy as np


def exact(x,w,k):
    x=np.asarray(x,float);w=np.asarray(w,float);n=len(x);k=min(k,n)
    if n<2 or k<1 or np.any(w<=0):raise ValueError('invalid input')
    out=np.zeros(n);a=x*w
    for r in range(k):
        # r selected points in total: all other points absent.
        if r==0:
            out-=np.abs(x)/n
            continue
        sets=np.array(list(combinations(range(n),r)),dtype=int)
        W=w[sets].sum(axis=1);A=a[sets].sum(axis=1);u=-np.abs(A/W)
        coef=1/(n*math.comb(n-1,r))
        for i in range(n):
            mask=np.all(sets!=i,axis=1)
            out[i]+=coef*np.sum(-np.abs((A[mask]+a[i])/(W[mask]+w[i]))-u[mask])
    if k<n:
        # For K selected neighbors, their last index e fixes the absent prefix;
        # all farther points are integrated out in the Bernoulli-p integral.
        sets=np.array(list(combinations(range(n),k)),dtype=int)
        e=sets[:,-1];W=w[sets].sum(axis=1);A=a[sets].sum(axis=1)
        u=-np.abs(A/W)
        factor=np.array([1/((j+1)*math.comb(int(j),k)) if j>=k else 0. for j in range(n)])
        for i in range(n):
            mask=(e>i)&np.all(sets!=i,axis=1)
            ee=e[mask];new=-np.abs((A[mask]-a[ee]+a[i])/(W[mask]-w[ee]+w[i]))
            out[i]+=np.sum(factor[ee]*(new-u[mask]))
    return out


def exact_chunked(x,w,k,chunk_size=20000):
    """Same exact method with bounded working memory for larger N."""
    from itertools import islice
    x=np.asarray(x,float);w=np.asarray(w,float);n=len(x);k=min(k,n)
    if n<2 or k<1 or np.any(w<=0):raise ValueError('invalid input')
    a=x*w;out=-np.abs(x)/n
    for r in range(1,k+1):
        iterator=combinations(range(n),r)
        coeff=1/(n*math.comb(n-1,r)) if r<k else 0.
        factor=np.array([1/((j+1)*math.comb(j,k)) if j>=k else 0. for j in range(n)]) if r==k and k<n else None
        if r==k and k==n:break
        while True:
            block=list(islice(iterator,chunk_size))
            if not block:break
            sets=np.asarray(block,dtype=int);W=w[sets].sum(axis=1);A=a[sets].sum(axis=1);u=-np.abs(A/W)
            if r<k:
                for i in range(n):
                    mask=np.all(sets!=i,axis=1)
                    out[i]+=coeff*np.sum(-np.abs((A[mask]+a[i])/(W[mask]+w[i]))-u[mask])
            else:
                e=sets[:,-1]
                for i in range(n):
                    mask=(e>i)&np.all(sets!=i,axis=1)
                    ee=e[mask];new=-np.abs((A[mask]-a[ee]+a[i])/(W[mask]-w[ee]+w[i]))
                    out[i]+=np.sum(factor[ee]*(new-u[mask]))
    return out
