from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from knn_exact_sets import exact
from knn_exact_sets import exact_chunked
from weighted_exact import exact as exhaustive
rng=np.random.default_rng(7994)
for n in [3,5,8,10]:
    for k in range(1,min(n,5)+1):
        for j in range(4):
            x=rng.uniform(-1,1,n);w=rng.uniform(.1,2,n)
            np.testing.assert_allclose(exact(x,w,k),exhaustive(x,w,k),atol=1e-12)
            np.testing.assert_allclose(exact_chunked(x,w,k,7),exhaustive(x,w,k),atol=1e-12)
print('Passed 64 nearest-subset versus exhaustive checks.')
