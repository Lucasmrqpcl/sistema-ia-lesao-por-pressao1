"""Treina regressão ridge com kernel sobre descritores DINOv2, usando apenas treino para ajuste."""
import os
os.environ['OPENBLAS_NUM_THREADS']='3'
import numpy as np
from pathlib import Path
import json
def normal(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def descritor(x):
    return np.concatenate([normal(i) for i in np.split(x,2,axis=1)],axis=1)/np.sqrt(2.)
def soft(x):
    a=np.exp(x-x.max(axis=1,keepdims=True))
    return a/a.sum(axis=1,keepdims=True)
def kernel(x,ref,gamma):
    return np.exp(gamma*(x@ref.T-1))
def prever(d,x):
    return soft((kernel(descritor(x),d['ref'],float(d['gamma']))@d['coef'])*float(d['scale']))
def fit():
    raw=np.load('dino_features.npy')
    data=np.load('features_lpp.npz')
    train=np.isin(data['g'],['treino','novo_treino','fig_treino'])
    assert len(raw)==len(train) and train.sum()==1174
    x=descritor(raw[train]);y=data['y'][train]
    Y=np.eye(4)[y]
    best=np.inf
    # Resíduos leave-one-out analíticos do classificador regularizado.
    for gamma in [1.,3.,6.]:
        k=kernel(x,x,gamma)
        for reg in [.01,.1,.5]:
            inv=np.linalg.inv(k+reg*np.eye(len(k)))
            coef=inv@Y
            oof=Y-coef/np.diag(inv)[:,None]
            for scale in np.arange(2.,15.,.25):
                score=-np.log(soft(oof*scale)[np.arange(len(x)),y]).mean()
                if score<best:
                    best=score
                    params=dict(ref=x,coef=coef,gamma=gamma,reg=reg,scale=scale)
    np.savez('classificador_dino.npz',**params)
    print('OOF',best,params['gamma'],params['reg'],params['scale'])
if __name__=='__main__':fit()
