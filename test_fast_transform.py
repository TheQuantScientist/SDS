"""Check fast transform against inclusion-probability quadrature exactly."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from knn_fast_fourier import integrated_marginals
from weighted_knn_fourier import _marginals
rng=np.random.default_rng(643)
for n in [3,6,10,20,40,80,160]:
    p,pw=np.polynomial.legendre.leggauss((n+1)//2);p=(p+1)/2;pw/=2
    for k in ([1,2,3,5] if n>=80 else [1,2,3,min(5,n),n]):
        if k>n:continue
        for repeat in range(3):
            z=rng.uniform(.1,1,(4,n))*np.exp(1j*rng.uniform(-3,3,(4,n)))
            actual=integrated_marginals(z,k,unsafe_large_k=True)
            reference=sum(weight*_marginals(z,prob,k) for prob,weight in zip(p,pw))
            np.testing.assert_allclose(actual,reference,atol=1e-9,rtol=1e-8)
print('Passed fast-transform versus exact inclusion-polynomial quadrature checks.')
