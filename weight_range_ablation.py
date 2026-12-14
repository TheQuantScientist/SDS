"""Paired ablation of the lower exponential-mesh cutoff for wide weights."""
import csv
import multiprocessing as mp
import os
import sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from weighted_exact import exact
from knn_series import shapley

def run(job):
    k,seed=job;n=12;rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,n);rng.uniform(.2,1,n);w=np.exp(rng.uniform(-3,3,n))
    ref=exact(x,w,k);out=[]
    for terms in [512,2048]:
        for lower in [12.,20.]:
            value,bound=shapley(x,w,k,terms=terms,laplace='sinc',sinc_lower=lower)
            out.append([k,seed,terms,lower,float(max(abs(value-ref))),bound])
    return out

def main():
    jobs=[(k,923000+k*20+i) for k in [2,5,10] for i in range(10)]
    with mp.Pool(min(8,os.cpu_count() or 1)) as pool:groups=pool.map(run,jobs)
    rows=[r for group in groups for r in group]
    with (ROOT/'weight_range_ablation_results.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['k','seed','terms','lower_exponent','max_error','real_arithmetic_bound']);writer.writerows(rows)
    for terms in [512,2048]:
        for lower in [12.,20.]:
            a=np.array([r[4:] for r in rows if r[2]==terms and r[3]==lower])
            print(terms,lower,'mean',a[:,0].mean(),'worst',a[:,0].max(),'maxbound',a[:,1].max(),flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
