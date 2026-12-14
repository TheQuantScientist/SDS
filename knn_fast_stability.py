"""Probe cancellation in integrated transforms as K approaches N."""
import csv
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from knn_fast_fourier import integrated_marginals
from weighted_knn_fourier import _marginals

rng=np.random.default_rng(27242)
rows=[]
for n in [40, 80, 160]:
    p,pw=np.polynomial.legendre.leggauss((n+1)//2)
    p=(p+1)/2
    pw/=2
    for k in [5, n//4, n//2, 3*n//4, n]:
        for case in ['near_one','oscillatory']:
            if case=='near_one':
                z=rng.uniform(.95,1,(1,n))*np.exp(1j*rng.uniform(-.05,.05,(1,n)))
            else:
                z=rng.uniform(.5,1,(1,n))*np.exp(1j*rng.uniform(-3,3,(1,n)))
            start=time.perf_counter()
            actual=integrated_marginals(z,k,unsafe_large_k=True)
            fast_time=time.perf_counter()-start
            start=time.perf_counter()
            ref=sum(weight*_marginals(z,prob,k) for prob,weight in zip(p,pw))
            slow_time=time.perf_counter()-start
            err=np.max(np.abs(actual-ref))
            rows.append([n,k,case,err,fast_time,slow_time])
            print(*rows[-1],flush=True)
with (Path(__file__).resolve().parent/'knn_fast_stability_results.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['n','k','case','max_abs_error','fast_seconds','reference_seconds'])
    writer.writerows(rows)
