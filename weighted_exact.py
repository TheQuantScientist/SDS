"""Vectorized exhaustive weighted-mean Shapley reference for small N."""
import math
import numpy as np


def exact(x,w,k=None):
    x=np.asarray(x,float);w=np.asarray(w,float);n=len(x)
    if n>22:raise ValueError('Exhaustive reference limited to N<=22')
    if k is None:k=n
    if k<1:raise ValueError('K must be positive')
    numerator=np.array([0.]);denominator=np.array([0.]);counts=np.array([0],dtype=np.uint8)
    neighbors=np.array([0],dtype=np.uint8)
    for i in range(n):
        included=neighbors<k
        numerator=np.r_[numerator,numerator+included*x[i]*w[i]]
        denominator=np.r_[denominator,denominator+included*w[i]]
        neighbors=np.r_[neighbors,neighbors+included]
        counts=np.r_[counts,counts+1]
    utility=np.zeros(len(numerator));utility[1:]=-np.abs(numerator[1:]/denominator[1:])
    idx=np.arange(1<<n,dtype=np.uint32)
    coeff=np.array([1/(n*math.comb(n-1,m)) for m in range(n)])
    out=np.zeros(n)
    for i in range(n):
        bit=np.uint32(1<<i);s=idx[(idx&bit)==0]
        out[i]=np.sum(coeff[counts[s]]*(utility[s|bit]-utility[s]))
    return out
