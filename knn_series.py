"""Finite cosine-series approximation; error bound assumes exact arithmetic.

This is exploratory research, not a floating-point certified implementation.
The fixed-weight top-K game and all-points counting are as in Lyu & Peng 2026.
"""
import math
import numpy as np
from knn_fast_fourier import integrated_marginals

def rule(weights,k,intervals=128,tail_exponent=24.):
    """Midpoint Laplace rule and rigorous real-arithmetic absolute error bound."""
    w=np.asarray(weights,float)
    if np.any(w<=0) or intervals<1 or tail_exponent<=0:
        raise ValueError('invalid weights or quadrature parameters')
    k=min(k,len(w))
    lo=float(w.min())
    hi=float(np.sum(np.sort(w)[-k:]))
    upper=tail_exponent/lo
    endpoints=np.expm1(np.linspace(0,np.log1p(upper*hi),intervals+1))/hi
    a=endpoints[:-1]
    width=np.diff(endpoints)
    # Supremum of W^2 exp(-a W) over W in [lo,hi].
    arg=np.clip(np.divide(2.,a,out=np.full_like(a,np.inf),where=a>0),lo,hi)
    err=np.sum(width**3 * arg**2 * np.exp(-a*arg))/24
    err+=np.exp(-upper*lo)/lo
    return a+width/2,width,float(err)

def sinc_rule(weights,h=.5,lower_exponent=12.,upper_exponent=24.):
    """Exponential-mesh Laplace rule with an exact-real error bound.

    Uses Poisson summation and |Gamma(1+it)|^2=pi*t/sinh(pi*t).
    As everywhere in this module, no floating-point errors are bounded.
    """
    w=np.asarray(weights,float)
    if np.any(w<=0) or h<=0 or lower_exponent<=0 or upper_exponent<=1:
        raise ValueError('invalid sinc quadrature parameters')
    lo=float(w.min())
    jmin=math.floor(-lower_exponent/h)
    jmax=math.ceil(math.log(upper_exponent)/h)
    js=np.arange(jmin,jmax+1)
    nodes=np.exp(h*js)/lo
    quadrature_weights=h*nodes
    q=math.exp(-math.pi**2/h)
    discretization=4*math.pi/math.sqrt(h)*q/((1-q)**2*math.sqrt(1-q**4))
    low=h*math.exp(jmin*h)/(math.exp(h)-1)
    high=math.exp(-math.exp(jmax*h))
    return nodes,quadrature_weights,(discretization+low+high)/lo

def tolerance_parameters(delta,weights,k,epsilon):
    """Choose exact-real error-bound parameters; does not bound float errors."""
    x=np.asarray(delta,float);w=np.asarray(weights,float)
    if len(x)!=len(w) or len(x)<2 or np.any(w<=0) or k<1 or epsilon<=0:
        raise ValueError('invalid input')
    k=min(k,len(x))
    bound_a=float(np.sum(np.sort(np.abs(w*x))[-k:]))
    if bound_a==0:return {'terms':1,'sinc_h':.5,'sinc_lower':12.,'tail_exponent':24.}
    b=bound_a/min(w)
    if epsilon>b:
        epsilon=b
    z=epsilon/(32*b)
    h=1/(1+math.log(1/z))
    lower=-math.log(z*(-math.expm1(-h))/h)
    return {'terms':max(1,math.ceil(4*b/(math.pi**2*epsilon))),
            'sinc_h':h,'sinc_lower':lower,'tail_exponent':math.log(1/z)}

def shapley(delta,weights,k,terms=1000,intervals=128,tail_exponent=24.,block=128,
            laplace='midpoint',sinc_h=.5,sinc_lower=12.):
    """Return (value, exact-real uniform bound). Float roundoff is NOT bounded.

    Uses zero utility for the empty coalition. For K>10 the underlying
    alternating-coefficient calculation is blocked due to instability.
    """
    x=np.asarray(delta,float);w=np.asarray(weights,float);n=len(x)
    if len(w)!=n or n<2 or k<1 or terms<1 or np.any(w<=0):
        raise ValueError('invalid input')
    k=min(k,n)
    if k>10:
        raise ValueError('K>10 not supported by this floating-point implementation')
    bound_a=float(np.sum(np.sort(np.abs(w*x))[-k:]))
    if bound_a==0:
        return np.zeros(n),0.
    if laplace=='midpoint':
        us,uw,laplace_error=rule(w,k,intervals,tail_exponent)
    elif laplace=='sinc':
        us,uw,laplace_error=sinc_rule(w,sinc_h,sinc_lower,tail_exponent)
    else:raise ValueError('unknown Laplace rule')
    # Sum_{m>=M} 1/(2m+1)^2 <= 1/(4M), by convexity.
    trunc=bound_a/(np.pi**2*terms)
    theoretical_bound=2*(trunc/np.min(w)+(bound_a+trunc)*laplace_error)
    result=np.zeros(n)
    for u,weight in zip(us,uw):
        z=np.exp(-u*w)
        d0=integrated_marginals(z[None,:],k)[0]-(z-1)/n
        accum=np.zeros(n)
        for start in range(0,terms,block):
            m=np.arange(start,min(start+block,terms))
            odd=2*m+1
            omega=np.pi*odd/bound_a
            phase=np.exp(1j*omega[:,None]*(w*x)[None,:])
            dc=integrated_marginals(z[None,:]*phase,k)
            dc-=(z[None,:]*phase-1)/n
            accum+=np.sum(dc.real/(odd[:,None]**2),axis=0)
        result-=weight*(bound_a*d0/2-4*bound_a*accum/np.pi**2)
    result-=np.abs(x)/n
    return result,float(theoretical_bound)
