"""Exploratory Fourier approximation for absolute-loss weighted KNN Shapley.

Fixed neighbor ordering, positive weights, default prediction at the validation
target, and v(S)=-|weighted mean of up to K nearest residuals|. Uses a
Bernoulli-inclusion integral and prefix/suffix transforms. Numerical accuracy
is not certified. See Lyu and Peng (2026) for related squared-loss machinery
and their more general rounded-target absolute-loss baseline.
"""
import numpy as np


def midpoint_error_bound(delta,weights,k,limit_u,limit_t,steps_u,steps_t,projected=False):
    """Conservative exact-real bound for a *different*, midpoint-only rule.

    This bound assumes uniform midpoint quadrature on both [0,limit_u] and
    [0,limit_t], exact Gauss-Legendre inclusion-probability integration, no
    tail correction, and exact arithmetic. It does NOT certify ``shapley``,
    which uses log-Gauss quadrature, floating-point arithmetic, and optionally
    a heuristic tail correction. Kept here for theoretical investigation.
    """
    x=np.asarray(delta,float);w=np.asarray(weights,float);n=len(x)
    if n<2 or np.any(w<=0) or k<1 or min(limit_u,limit_t,steps_u,steps_t)<=0:
        raise ValueError('invalid input')
    max_error=np.max(np.abs(x));wmin=np.min(w);wmax=min(k,n)*np.max(w)
    tail_u=2*max_error*np.exp(-wmin*limit_u)
    tail_t=8/(np.pi*limit_t*wmin)
    q_u=(2/np.pi)*limit_t*limit_u**3/(24*steps_u**2)*max_error**2*wmax**4
    q_t=(2/np.pi)*limit_u*limit_t**3/(24*steps_t**2)*max_error**4*wmax**4/6
    return (tail_u+tail_t+q_u+q_t)*(2 if projected else 1)


def _marginals(z,p,k):
    """Transforms of v(S+i)-v(S), before applying the loss integral."""
    z=np.asarray(z);batch,n=z.shape;k=min(k,n);q=1-p
    prefix=np.zeros((batch,n+1,k),dtype=z.dtype);prefix[:,0,0]=1
    for j in range(n):
        prefix[:,j+1,:]=q*prefix[:,j,:]
        if k>1:prefix[:,j+1,1:]+=p*z[:,j,None]*prefix[:,j,:-1]
    suffix=np.ones((batch,n+1,k+1),dtype=z.dtype)
    for j in range(n-1,-1,-1):
        suffix[:,j,1:]=q*suffix[:,j+1,1:]+p*z[:,j,None]*suffix[:,j+1,:-1]
    delta=np.zeros((batch,n),dtype=z.dtype)
    for r in range(k):
        # prefix[:,i,r] is zero when fewer than r prior points exist.
        delta+=prefix[:,:n,r]*(z*suffix[:,1:,k-r-1]-suffix[:,1:,k-r])
    return delta


def shapley(delta,weights,k,limit=200.,grid=2000,u_nodes=48,block=128,tail_correct=True):
    x=np.asarray(delta,float);w=np.asarray(weights,float);n=len(x)
    if n<2 or k<1 or np.any(w<=0):raise ValueError('invalid N, K or weights')
    k=min(k,n)
    p,pw=np.polynomial.legendre.leggauss((n+1)//2);p=(p+1)/2;pw=pw/2
    nodes,uw=np.polynomial.legendre.leggauss(u_nodes)
    maxlog=np.log1p(20*np.max(w)/np.min(w));v=(nodes+1)*maxlog/2
    u=np.expm1(v)/np.max(w);uw=uw*maxlog/2*np.exp(v)/np.max(w)
    h=limit/grid;acc=np.zeros(n);tail=np.zeros(n)
    for uu,wu in zip(u,uw):
        ew=np.exp(-uu*w)
        for pp,wp in zip(p,pw):
            empty=(1-pp)**(n-1)
            d0=_marginals(ew[None,:],pp,k)[0]
            # Empty-coalition contribution is evaluated exactly below.
            d0_nonempty=d0-empty*(ew-1)
            tail+=wu*wp*d0_nonempty
            for start in range(0,grid,block):
                t=(np.arange(start,min(grid,start+block))+.5)*h
                phase=np.exp(1j*t[:,None]*(w*x)[None,:])
                dc=_marginals(ew[None,:]*phase,pp,k)
                dc_nonempty=dc-empty*(ew[None,:]*phase-1)
                diff=d0_nonempty[None,:]-dc_nonempty.real
                acc+=wu*wp*h*np.sum(diff/(t[:,None]**2),axis=0)
    if tail_correct:acc+=tail/limit
    return -np.abs(x)/n-(2/np.pi)*acc


def brute(delta,weights,k):
    import math
    from itertools import combinations
    x=np.asarray(delta,float);w=np.asarray(weights,float);n=len(x);out=np.zeros(n)
    def utility(s):
        if not s:return 0.
        j=np.array(sorted(s)[:k]);return -abs(w[j]@x[j]/w[j].sum())
    for i in range(n):
        others=[j for j in range(n) if j!=i]
        for m in range(n):
            out[i]+=sum(utility(s+(i,))-utility(s) for s in combinations(others,m))/math.comb(n-1,m)/n
    return out
