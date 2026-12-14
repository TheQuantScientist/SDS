"""Permutation estimator for weighted nearest-neighbor Data Shapley."""
import numpy as np


def monte(x,w,k,count,rng):
    n=len(x);total=np.zeros(n);done=0
    while done<count:
        batch=min(2000,count-done);perms=np.argsort(rng.random((batch,n)),axis=1)
        selected=np.zeros((batch,n),bool);prev=np.zeros(batch);values=np.zeros((batch,n));r=np.arange(batch)
        for j in range(n):
            selected[r,perms[:,j]]=True
            if j>=k:
                drop=np.max(np.where(selected,np.arange(n)[None,:],-1),axis=1)
                selected[r,drop]=False
            score=-np.abs((selected@(w*x))/(selected@w))
            values[r,perms[:,j]]=score-prev;prev=score
        total+=values.sum(axis=0);done+=batch
    return total/count
