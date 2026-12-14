"""Exhaustively verify prefix/suffix transforms independently of quadrature."""
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from weighted_knn_fourier import _marginals
rng=np.random.default_rng(5701)
for repeat in range(100):
    n=int(rng.integers(2,9));k=int(rng.integers(1,n+1));p=float(rng.uniform(.02,.98))
    z=rng.uniform(.1,1,n)*np.exp(1j*rng.uniform(-3,3,n))
    actual=_marginals(z[None,:],p,k)[0];expected=np.zeros(n,dtype=complex)
    for i in range(n):
        others=[j for j in range(n) if j!=i]
        for m in range(n):
            for subset in combinations(others,m):
                prior=np.prod(z[list(sorted(subset)[:k])])
                post=np.prod(z[list(sorted(subset+(i,))[:k])])
                expected[i]+=p**m*(1-p)**(n-1-m)*(post-prior)
    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-11)
print('Passed 100 exhaustive KNN transform checks.')
