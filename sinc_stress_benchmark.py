"""Independent exact-reference stress tests for the main sinc series rule."""
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from weighted_exact import exact
from knn_series import shapley

def run(job):
    scenario,k,seed=job;n=12;rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,n);w=rng.uniform(.2,1,n)
    if scenario=='lattice':
        w=np.ones(n);x=rng.choice([-1.,-.5,0.,.5,1.],n)
    elif scenario=='cancel':
        x=rng.uniform(-.1,.1,n)
        for j in range(0,n,2):x[j+1]=-x[j]*w[j]/w[j+1]
    elif scenario=='wide_weights':w=np.exp(rng.uniform(-3,3,n))
    elif scenario=='near_cancel':
        x=rng.uniform(-.1,.1,n)
        for j in range(0,n,2):x[j+1]=-x[j]*w[j]/w[j+1]+rng.uniform(-1e-8,1e-8)
    elif scenario=='sparse':
        x[:]=0.;x[rng.choice(n,2,replace=False)]=rng.uniform(-1,1,2)
    ref=exact(x,w,k);out=[]
    for terms in [128,512,2048]:
        start=time.perf_counter();value,bound=shapley(x,w,k,terms=terms,laplace='sinc')
        seconds=time.perf_counter()-start
        goal=-abs(w[:k]@x[:k]/sum(w[:k]))
        out.append([scenario,k,seed,terms,float(max(abs(value-ref))),
                    float(np.sqrt(np.mean((value-ref)**2))),float(abs(sum(value)-goal)),
                    bound,seconds])
    return out

def main():
    families=['continuous','lattice','cancel','wide_weights','near_cancel','sparse']
    jobs=[(s,k,920000+j*1000+k*20+i) for j,s in enumerate(families)
          for k in [2,5,10] for i in range(10)]
    with mp.Pool(min(8,os.cpu_count() or 1)) as pool:groups=pool.map(run,jobs)
    rows=[r for g in groups for r in g]
    with (ROOT/'sinc_stress_results.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['scenario','k','seed','terms','max_error','rmse',
                      'efficiency_error','real_arithmetic_bound','seconds']);writer.writerows(rows)
    for s in families:
        for terms in [128,512,2048]:
            a=np.array([r[4:] for r in rows if r[0]==s and r[3]==terms])
            print(s,terms,'mean',a[:,0].mean(),'worst',a[:,0].max(),
                  'bound max',a[:,3].max(),flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
