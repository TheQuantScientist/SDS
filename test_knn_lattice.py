"""Validate the independently implemented lattice comparator."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from knn_lattice import exact
from weighted_exact import exact as brute
rng=np.random.default_rng(1139)
for n in [3,5,8,10]:
    for k in [1,2,min(4,n),n]:
        for _ in range(4):
            w=rng.integers(1,5,n);a=rng.integers(-5,6,n)
            actual=exact(w,a,k)
            ref=brute(a/w,w,k)
            np.testing.assert_allclose(actual,ref,atol=2e-11,rtol=2e-11)
print('Passed 64 lattice versus exhaustive checks.')
