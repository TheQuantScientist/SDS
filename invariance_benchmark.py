"""Metamorphic checks for weight- and target-scale equivariance."""
import csv
import multiprocessing as mp
import os
import sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from knn_series import shapley

def run(seed):
    rng=np.random.default_rng(seed);n=20;k=5
    x=rng.uniform(-1,1,n);w=np.exp(rng.uniform(-2,2,n))
    ref,bound=shapley(x,w,k,terms=512,laplace='sinc');out=[]
    for scale in [1e-12,1e-9,1e-6,1e-3,1.,1e3,1e6,1e9,1e12]:
        value,_=shapley(x,w*scale,k,terms=512,laplace='sinc')
        out.append(['weight',seed,scale,float(max(abs(value-ref)))])
    for scale in [-1e6,-1e3,-1.,-1e-3,-1e-6,1e-6,1e-3,1.,1e3,1e6]:
        value,_=shapley(x*scale,w,k,terms=512,laplace='sinc')
        out.append(['target',seed,scale,float(max(abs(value/abs(scale)-ref)))])
    return out

def main():
    with mp.Pool(min(8,os.cpu_count() or 1)) as pool:groups=pool.map(run,range(938000,938020))
    rows=[r for g in groups for r in g]
    with (ROOT/'invariance_results.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['transformation','seed','scale','normalized_max_difference']);writer.writerows(rows)
    for kind in ['weight','target']:
        a=[r[3] for r in rows if r[0]==kind]
        print(kind,'cases',len(a),'worst deviation',max(a),flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
