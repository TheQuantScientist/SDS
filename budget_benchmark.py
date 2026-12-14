"""Predefined accuracy/time curves on regression games with exact references."""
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
from regression_benchmark import load
from weighted_exact import exact
from knn_exact_sets import exact_chunked
from knn_lattice import exact as lattice
from knn_series import shapley
from permutation import monte

def run(job):
    name,n,seed=job;k=5;rng=np.random.default_rng(seed)
    f,y=load(name);idx=rng.choice(len(y),n+1,replace=False);f=f[idx].copy();y=y[idx]
    mu=f[:n].mean(0);sd=f[:n].std(0);f=(f-mu)/np.where(sd>1e-9,sd,1)
    dist=np.sum((f[:n]-f[n])**2,axis=1);order=np.argsort(dist,kind='stable');dist=dist[order]
    w=np.maximum(.2,np.exp(-dist/(2*max(np.median(dist),1e-12))))
    x=(y[:n]-y[n])[order];scale=max(abs(x));x/=scale
    start=time.perf_counter();ref=exact(x,w,k) if n==20 else exact_chunked(x,w,k)
    exact_time=time.perf_counter()-start
    out=[]
    def add(method,budget,rep,v,t,bound=float('nan')):
        out.append([name,n,k,seed,method,budget,rep,float(max(abs(v-ref))),
                    float(np.sqrt(np.mean((v-ref)**2))),float(bound),t,exact_time,scale])
    for terms in [32,128,512,2048]:
        start=time.perf_counter();v,bound=shapley(x,w,k,terms=terms,laplace='sinc')
        add('series_sinc',terms,0,v,time.perf_counter()-start,bound)
    for levels in ([8,16,32,64] if n==20 else [8,16,32]):
        ws=max(w)/levels;ns=max(abs(w*x))/levels
        iw=np.maximum(1,np.rint(w/ws)).astype(int);ia=np.rint(w*x/ns).astype(int)
        ratio=iw*ws/w
        tv=(np.sqrt(max(ratio))-np.sqrt(min(ratio)))/(np.sqrt(max(ratio))+np.sqrt(min(ratio)))
        bound=2*(max(abs(x-ia*ns/(iw*ws)))+(max(x)-min(x))*tv)
        start=time.perf_counter();v=lattice(iw,ia,k,ns/ws)
        add('lattice',levels,0,v,time.perf_counter()-start,bound)
    for samples in [10000,100000,500000]:
        for rep in range(2):
            start=time.perf_counter();v=monte(x,w,k,samples,rng)
            add('permutation',samples,rep,v,time.perf_counter()-start)
    return out

def main():
    jobs=[(name,20,510000+j*1000+i) for j,name in enumerate(['wine','auto']) for i in range(3)]
    jobs += [(name,40,520000+j*1000+i) for j,name in enumerate(['wine','auto']) for i in range(2)]
    with mp.Pool(3) as pool:groups=pool.map(run,jobs)
    rows=[r for group in groups for r in group]
    with (ROOT/'budget_results.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','n','k','seed','method','budget','repeat','max_error','rmse',
                         'real_arithmetic_bound','seconds','exact_seconds','target_scale'])
        writer.writerows(rows)
    for n in [20,40]:
        for method,budget in [('series_sinc',32),('series_sinc',128),('series_sinc',512),('series_sinc',2048),
                              ('lattice',16),('lattice',32),('lattice',64),
                              ('permutation',10000),('permutation',100000),('permutation',500000)]:
            a=np.array([[r[7],r[10]] for r in rows if r[1]==n and r[4]==method and r[5]==budget])
            if len(a):print(n,method,budget,'mean max error',a[:,0].mean(),
                            'mean sec',a[:,1].mean(),flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
