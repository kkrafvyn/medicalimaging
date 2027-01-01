import numpy as np

def hierarchical_probabilities(probabilities, parents):
    p=np.asarray(probabilities,float).copy()
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid probabilities')
    if len(parents)!=len(p): raise ValueError('Invalid hierarchy')
    for i,parent in enumerate(parents):
        if parent is not None:
            if not isinstance(parent,int) or not 0<=parent<i: raise ValueError('Parents must precede children')
            p[i]=min(p[i],p[parent])
    return p

def consensus_masks(masks,threshold=.5):
    a=np.asarray(masks)
    if a.ndim<3 or not len(a) or not np.isin(a,[0,1]).all() or not 0<threshold<=1: raise ValueError('Invalid masks')
    votes=a.mean(axis=0)
    return votes>=threshold,4*votes*(1-votes)
