"""Necessary crossing deadlines derived from continuous goal separators.
Exact time offset along the analytic motion primitive is computed in bins.
The deadline is imposed only if a route is fixed and permanently occupies
its certified blocker goal; other agents may be replanned freely.
"""
import numpy as np
from cut_certificate import certificate

def preprocess(graph,cfg,file):
    xy,off,nb,du=graph;src=np.repeat(np.arange(len(xy)),np.diff(off));a=xy[src];b=xy[nb]
    # symmetric edges sorted in CSR; use exact edge mapping.
    E=len(nb);keys=src.astype(np.int64)*len(xy)+nb
    rev=np.searchsorted(keys,nb.astype(np.int64)*len(xy)+src).astype(np.int32)
    assert np.all(keys[rev]==nb.astype(np.int64)*len(xy)+src)
    constraints={}
    for rec in certificate(file)['certificates']:
        if rec['kind']!='goal':continue
        q,x=rec['axis'],rec['section_x']
        ix=np.flatnonzero((a[:,q]<x)!=(b[:,q]<x))
        f=(x-a[ix,q])/(b[ix,q]-a[ix,q]);L=np.linalg.norm(b[ix]-a[ix],axis=1)
        v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max));ta=v/cfg.a_max;T=2*ta+(L-v*v/cfg.a_max)/v
        d=f*L;w=.5*cfg.a_max*ta**2
        tp=np.where(d<w,np.sqrt(2*d/cfg.a_max),np.where(d>L-w,T-np.sqrt(2*np.maximum(0,L-d)/cfg.a_max),ta+(d-w)/v))
        offset=tp/T*du[ix]
        constraints[rec['robot']]=(ix,offset,rec['mandatory_demands'])
    return rev,constraints

def combine(base_hi,routes,cn):
    hi=base_hi.copy();owner=np.full(len(hi),-1,np.int32)
    for j,(i,r) in enumerate(routes.items()):
        if i not in cn:continue
        ix,offset,_=cn[i]
        # Keep a small positive tolerance: at the exact arrival instant
        # a fixed terminal blocks the entire section. The new crossing
        # departure must be *strictly earlier* than arrival - offset.
        bound=np.ceil(float(r.ticks[-1])-offset+1e-9).astype(np.int32)-1
        mask=bound<hi[ix];p=ix[mask];hi[p]=bound[mask];owner[p]=j
    return hi,owner
