"""Check finite-series construction against exact KNN games."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from knn_series import shapley,rule,sinc_rule,tolerance_parameters
from weighted_exact import exact

rng=np.random.default_rng(5511)
for seed in range(20):
    n=8;k=1+seed%8
    x=rng.uniform(-1,1,n);w=np.exp(rng.uniform(-2,2,n))
    if seed%4==0:x[1]=-x[0]*w[0]/w[1]
    estimate,bound=shapley(x,w,k,terms=250,intervals=180)
    truth=exact(x,w,k)
    err=max(abs(estimate-truth))
    assert err<=bound+1e-12,(seed,err,bound)
    u,du,qerr=rule(w,k,180)
    for v in np.linspace(min(w),sum(sorted(w)[-k:]),101):
        assert abs(sum(du*np.exp(-u*v))-1/v)<=qerr+1e-12
    estimate2,bound2=shapley(x,w,k,terms=250,laplace='sinc')
    assert max(abs(estimate2-truth))<=bound2+1e-12,(seed,bound2)
    u,du,qerr=sinc_rule(w)
    for v in np.geomspace(min(w),sum(sorted(w)[-k:]),101):
        assert abs(sum(du*np.exp(-u*v))-1/v)<=qerr+1e-12
    if seed<8:
        pars=tolerance_parameters(x,w,k,.05)
        estimate3,bound3=shapley(x,w,k,laplace='sinc',**pars)
        assert bound3<=.05+1e-12,(seed,bound3,pars)
        assert max(abs(estimate3-truth))<=bound3+1e-12
print('Passed 20 exact-game comparisons and numerical checks of both Laplace bounds.')
