"""Candidate fast Fourier approximation for weighted-KNN MAE Shapley.

Uses the known nearest-subset decomposition and removal identity of Lyu and
Peng (2026), replacing their squared-loss integral with an absolute-value
Fourier integral. Uncertified floating-point quadrature and tail correction.
"""
import math
import numpy as np


def integrated_marginals(z,k,*,unsafe_large_k=False):
    """All-player transforms. Large K suffers catastrophic cancellation."""
    z=np.asarray(z);batch,n=z.shape;k=min(k,n)
    if k>10 and not unsafe_large_k:
        raise ValueError('coefficient removal is unstable for large K; use shapley fallback')
    pre=np.zeros((batch,n+1,k),dtype=z.dtype);pre[:,0,0]=1
    for j in range(n):
        pre[:,j+1,:]=pre[:,j,:]
        if k>1:pre[:,j+1,1:]+=z[:,j,None]*pre[:,j,:-1]
    # Coalitions with fewer than K neighbors.
    g=np.ones((batch,n),dtype=z.dtype)
    subtotal=g/n
    for r in range(1,k):
        g=pre[:,n,r,None]-z*g
        subtotal+=g/(n*math.comb(n-1,r))
    out=(z-1)*subtotal
    # Coalitions with at least K neighbors: maintain suffix sums of the
    # polynomial coefficients required to remove each candidate point.
    sa=np.zeros((batch,k),dtype=z.dtype);sb=np.zeros((batch,k),dtype=z.dtype)
    for i in range(n-1,-1,-1):
        e=i+1
        if e<n and e>=k:
            c=1/((e+1)*math.comb(e,k))
            coeff=pre[:,e,::-1]*c
            sa+=coeff;sb+=coeff*z[:,e,None]
        power=np.ones(batch,dtype=z.dtype)
        for r in range(k):
            out[:,i]+=power*(z[:,i]*sa[:,r]-sb[:,r])
            power*=-z[:,i]
    return out


def shapley(delta,weights,k,limit=100.,grid=1000,u_nodes=32,block=128,tail_correct=True):
    x=np.asarray(delta,float);w=np.asarray(weights,float);n=len(x)
    if n<2 or k<1 or np.any(w<=0):raise ValueError('invalid N, K or weights')
    k=min(k,n)
    # Empirical safeguard, not a numerical certificate. The independent
    # inclusion-probability implementation avoids alternating removal sums.
    if k>10:
        from weighted_knn_fourier import shapley as inclusion_shapley
        return inclusion_shapley(x,w,k,limit,grid,u_nodes,block,tail_correct)
    nodes,uw=np.polynomial.legendre.leggauss(u_nodes)
    maxlog=np.log1p(20*np.max(w)/np.min(w));v=(nodes+1)*maxlog/2
    us=np.expm1(v)/np.max(w);uw=uw*maxlog/2*np.exp(v)/np.max(w)
    h=limit/grid;acc=np.zeros(n);tail=np.zeros(n)
    for u,wu in zip(us,uw):
        ew=np.exp(-u*w)
        d0=integrated_marginals(ew[None,:],k)[0]
        # Shapley weight of the empty coalition is 1/N.
        d0_nonempty=d0-(ew-1)/n
        tail+=wu*d0_nonempty
        for start in range(0,grid,block):
            t=(np.arange(start,min(grid,start+block))+.5)*h
            phase=np.exp(1j*t[:,None]*(w*x)[None,:])
            dc=integrated_marginals(ew[None,:]*phase,k)
            dc_nonempty=dc-(ew[None,:]*phase-1)/n
            acc+=wu*h*np.sum((d0_nonempty[None,:]-dc_nonempty.real)/t[:,None]**2,axis=0)
    if tail_correct:acc+=tail/limit
    return -np.abs(x)/n-(2/np.pi)*acc
