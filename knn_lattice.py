"""Independent dense lattice nearest-subset comparator based on Lyu/Peng.

Inputs are integer weights and integer weighted residuals; utility is
-numerator_scale*abs(sum(weighted_residual))/sum(weight). This exploratory
NumPy implementation uses floating-point counts and is not certified.
"""
import math
import numpy as np

def shift(x,dw,da):
    """Translate the last two coordinates with zero extension."""
    w,a=x.shape[-2:]
    if abs(dw)>=w or abs(da)>=a:return np.zeros_like(x)
    out=np.zeros_like(x)
    sw=slice(max(0,-dw),min(w,w-dw));tw=slice(max(0,dw),min(w,w+dw))
    sa=slice(max(0,-da),min(a,a-da));ta=slice(max(0,da),min(a,a+da))
    out[...,tw,ta]=x[...,sw,sa]
    return out

def exact(w,a,k,numerator_scale=1.):
    w=np.asarray(w,dtype=int);a=np.asarray(a,dtype=int);n=len(w);k=min(k,n)
    if n<2 or k<1 or len(a)!=n or np.any(w<=0):raise ValueError('invalid input')
    maxw=k*int(w.max());maxa=k*int(max(abs(a)))
    shape=(maxw+1,2*maxa+1);center=maxa
    util=np.zeros(shape)
    util[1:]=-numerator_scale*np.abs(np.arange(-maxa,maxa+1))[None,:]/np.arange(1,maxw+1)[:,None]
    pre=np.zeros((n+1,k,*shape));pre[0,0,0,center]=1.
    for j in range(n):
        pre[j+1]=pre[j]
        if k>1:pre[j+1,1:]+=shift(pre[j,:-1],int(w[j]),int(a[j]))
    out=np.zeros(n)
    for i in range(n):
        g=np.zeros(shape);g[0,center]=1.
        for r in range(k):
            if r:g=pre[n,r]-shift(g,int(w[i]),int(a[i]))
            out[i]+=(np.sum(shift(g,int(w[i]),int(a[i]))*util)-np.sum(g*util))/(n*math.comb(n-1,r))
    sa=np.zeros((k,*shape));sb=np.zeros((k,*shape))
    for i in range(n-1,-1,-1):
        e=i+1
        if e<n and e>=k:
            c=1/((e+1)*math.comb(e,k))
            sa+=pre[e,::-1]*c
            sb+=shift(pre[e,::-1],int(w[e]),int(a[e]))*c
        for r in range(k):
            value=np.sum(shift(sa[r],(r+1)*int(w[i]),(r+1)*int(a[i]))*util)
            value-=np.sum(shift(sb[r],r*int(w[i]),r*int(a[i]))*util)
            out[i]+=(-1)**r*value
    return out
