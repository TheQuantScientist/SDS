"""Large-query series self-consistency; no claim of exact reference."""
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
from knn_series import shapley

def run(job):
    name,n,seed=job;k=5;rng=np.random.default_rng(seed)
    f,y=load(name);ids=rng.choice(len(y),n+1,replace=False);f=f[ids].copy();y=y[ids]
    mu=f[:n].mean(0);sd=f[:n].std(0);f=(f-mu)/np.where(sd>1e-9,sd,1)
    dist=np.sum((f[:n]-f[n])**2,axis=1);order=np.argsort(dist,kind='stable');dist=dist[order]
    w=np.maximum(.2,np.exp(-dist/(2*max(np.median(dist),1e-12))))
    x=(y[:n]-y[n])[order];x/=max(abs(x))
    goal=-abs(w[:k]@x[:k]/sum(w[:k]));results={}
    for terms in [128,512,2048,4096]:
        start=time.perf_counter();v,b=shapley(x,w,k,terms=terms,laplace='sinc')
        results[terms]=(v,b,time.perf_counter()-start)
    reference=results[4096][0];num=int(np.ceil(.1*n));ix=set(np.argsort(reference)[-num:])
    out=[]
    for terms,(v,b,t) in results.items():
        recall=len(ix&set(np.argsort(v)[-num:]))/num
        out.append([name,n,k,seed,terms,float(max(abs(v-reference))),recall,
                    float(abs(sum(v)-goal)),b,t])
    return out

def main():
    jobs=[(name,n,1010000+j*10000+n*10+i)
          for j,name in enumerate(['wine','auto','airfoil'])
          for n in ([200] if name=='auto' else [200,400,800]) for i in range(2)]
    jobs.sort(key=lambda x:x[1],reverse=True)
    with (ROOT/'scaling_results.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['dataset','n','k','seed','terms','max_difference_to_4096',
                                              'top10_recall_to_4096','efficiency_error','real_arithmetic_bound','seconds'])
        with mp.Pool(min(8,os.cpu_count() or 1)) as pool:
            for count,rows in enumerate(pool.imap_unordered(run,jobs,chunksize=1),1):
                writer.writerows(rows);f.flush()
                print('completed',count,'of',len(jobs),rows[0][:4],flush=True)

if __name__=='__main__':
    mp.freeze_support();main()
