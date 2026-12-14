"""Original-target regression diagnostics with exhaustive references."""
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
from knn_series import shapley as series
from knn_lattice import exact as lattice
from knn_exact_sets import exact_chunked
from weighted_exact import exact
from permutation import monte

def load(name):
    if name=='wine':
        d=np.loadtxt(ROOT/'winequality-red.csv',delimiter=';',skiprows=1)
        return d[:,:-1],d[:,-1]
    if name=='airfoil':
        d=np.loadtxt(ROOT/'airfoil_self_noise.dat')
        return d[:,:-1],d[:,-1]
    if name!='auto':
        raise ValueError('unknown dataset')
    rows=[]
    with (ROOT/'auto-mpg.data').open() as f:
        for line in f:
            values=line.split()[:8]
            if len(values)==8 and '?' not in values:rows.append([float(v) for v in values])
    d=np.asarray(rows)
    return d[:,1:],d[:,0]

def run(job):
    name,n,seed=job;k=5;rng=np.random.default_rng(seed)
    features,targets=load(name);idx=rng.choice(len(targets),n+1,replace=False)
    f=features[idx].copy();y=targets[idx]
    mu=f[:n].mean(axis=0);sd=f[:n].std(axis=0)
    f=(f-mu)/np.where(sd>1e-9,sd,1)
    dist=np.sum((f[:n]-f[n])**2,axis=1);order=np.argsort(dist,kind='stable');dist=dist[order]
    w=np.maximum(.2,np.exp(-dist/(2*max(np.median(dist),1e-12))))
    x=(y[:n]-y[n])[order];scale=max(abs(x))
    if not scale:raise ValueError('constant targets for this game')
    x=x/scale
    start=time.perf_counter();ref=exact_chunked(x,w,k) if n>20 else exact(x,w,k)
    texact=time.perf_counter()-start
    out=[]
    def record(method,res,v,t,bound=float('nan')):
        out.append([name,n,k,seed,method,res,float(max(abs(v-ref))),
                    float(np.sqrt(np.mean((v-ref)**2))),bound,t,texact,scale])
    start=time.perf_counter();v,bound=series(x,w,k,terms=512,intervals=128)
    record('series',512,v,time.perf_counter()-start,bound)
    for levels in [8,16,32]:
        ws=max(w)/levels;ns=max(abs(w*x))/levels
        iw=np.maximum(1,np.rint(w/ws)).astype(int);ia=np.rint(w*x/ns).astype(int)
        ratio=iw*ws/w
        tv=(np.sqrt(max(ratio))-np.sqrt(min(ratio)))/(np.sqrt(max(ratio))+np.sqrt(min(ratio)))
        bound=2*(max(abs(x-ia*ns/(iw*ws)))+(max(x)-min(x))*tv)
        start=time.perf_counter();v=lattice(iw,ia,k,ns/ws)
        record('lattice',levels,v,time.perf_counter()-start,bound)
    start=time.perf_counter();v=monte(x,w,k,100000,rng)
    record('permutation',100000,v,time.perf_counter()-start)
    return out

def main():
    jobs=[(name,20,410000+j*1000+i) for j,name in enumerate(['wine','auto']) for i in range(5)]
    jobs += [(name,80,420000+j*1000+i) for j,name in enumerate(['wine','auto']) for i in range(2)]
    with mp.Pool(min(6,os.cpu_count() or 1)) as pool:groups=pool.map(run,jobs)
    rows=[r for group in groups for r in group]
    with (ROOT/'regression_results.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','n','k','seed','method','resolution','max_error','rmse',
                         'real_arithmetic_bound','seconds','exact_seconds','target_scale'])
        writer.writerows(rows)
    for n in [20,80]:
        for method,res in [('series',512),('lattice',8),('lattice',16),('lattice',32),('permutation',100000)]:
            a=np.array([[r[6],r[9]] for r in rows if r[1]==n and r[4]==method and r[5]==res])
            print(n,method,res,'games',len(a),'mean max error',a[:,0].mean(),
                  'worst error',a[:,0].max(),'mean seconds',a[:,1].mean(),flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
