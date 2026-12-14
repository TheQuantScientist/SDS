"""Prespecified multi-size original-target experiment with incremental output.

Times are subject to concurrent scheduling. Permutation counts are calibrated
per game to the observed 512-term series runtime, then independently repeated.
"""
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

HEADER=['dataset','n','k','seed','method','budget','repeat','max_error','rmse',
        'top10_recall','bottom10_recall','real_arithmetic_bound','seconds','exact_seconds','target_scale']

def run(job):
    name,n,k,seed=job;rng=np.random.default_rng(seed)
    f,y=load(name);idx=rng.choice(len(y),n+1,replace=False);f=f[idx].copy();y=y[idx]
    mu=f[:n].mean(0);sd=f[:n].std(0);f=(f-mu)/np.where(sd>1e-9,sd,1)
    dist=np.sum((f[:n]-f[n])**2,axis=1);order=np.argsort(dist,kind='stable');dist=dist[order]
    w=np.maximum(.2,np.exp(-dist/(2*max(np.median(dist),1e-12))))
    x=(y[:n]-y[n])[order];scale=max(abs(x));x/=scale
    start=time.perf_counter();ref=exact(x,w,k) if n==20 else exact_chunked(x,w,k)
    exact_time=time.perf_counter()-start
    num=max(1,int(np.ceil(.1*n)));rorder=np.argsort(ref,kind='stable');out=[]
    def add(method,budget,rep,v,t,bound=float('nan')):
        vorder=np.argsort(v,kind='stable')
        top=len(set(vorder[-num:])&set(rorder[-num:]))/num
        bottom=len(set(vorder[:num])&set(rorder[:num]))/num
        out.append([name,n,k,seed,method,budget,rep,float(max(abs(v-ref))),
                    float(np.sqrt(np.mean((v-ref)**2))),top,bottom,float(bound),t,exact_time,scale])
    for terms in [128,512]:
        start=time.perf_counter();v,bound=shapley(x,w,k,terms=terms,laplace='sinc')
        elapsed=time.perf_counter()-start
        add('series_sinc',terms,0,v,elapsed,bound)
        if terms==512:target_time=elapsed
    for levels in [16,32]:
        ws=max(w)/levels;ns=max(abs(w*x))/levels
        iw=np.maximum(1,np.rint(w/ws)).astype(int);ia=np.rint(w*x/ns).astype(int)
        ratio=iw*ws/w;tv=(np.sqrt(max(ratio))-np.sqrt(min(ratio)))/(np.sqrt(max(ratio))+np.sqrt(min(ratio)))
        bound=2*(max(abs(x-ia*ns/(iw*ws)))+(max(x)-min(x))*tv)
        start=time.perf_counter();v=lattice(iw,ia,k,ns/ws)
        add('lattice',levels,0,v,time.perf_counter()-start,bound)
    start=time.perf_counter();monte(x,w,k,10000,rng);calibration=time.perf_counter()-start
    samples=max(1000,min(500000,int(10000*target_time/max(calibration,1e-6))))
    for rep in range(3):
        start=time.perf_counter();v=monte(x,w,k,samples,rng)
        add('permutation',samples,rep,v,time.perf_counter()-start)
    return out

def main():
    jobs=[]
    for j,name in enumerate(['wine','auto']):
        for n,ks in [(20,[3,5,8]),(40,[3,5]),(80,[3,5])]:
            for k in ks:
                for i in range(4):jobs.append((name,n,k,610000+j*100000+n*100+k*10+i))
    # Interleave small and large jobs across the worker pool.
    rng=np.random.default_rng(619999);rng.shuffle(jobs)
    path=ROOT/'systematic_results.csv'
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(HEADER)
        with mp.Pool(min(8,os.cpu_count() or 1)) as pool:
            for count,rows in enumerate(pool.imap_unordered(run,jobs,chunksize=1),1):
                writer.writerows(rows);f.flush()
                print('completed',count,'of',len(jobs),'game',rows[0][:4],flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
