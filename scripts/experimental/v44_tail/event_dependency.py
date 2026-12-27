"""Temporal localization of cross-parent incompatibility.
A small per-window SCC is only a diagnostic, NOT a proof that fragments can
be independently swapped: adjacent window boundary states must match, or be repaired.
"""
import argparse,json,pathlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from spatial_donor import load
from solver import CRPRConfig,_load_config
from bundle_analysis import dependencies

def profile(a,b,diameter,dt,windows=(2,5,10)):
    n=len(a);H=max(max(len(x.samples) for x in a.values()),max(len(x.samples) for x in b.values()))
    def pad(p):
        q=p.samples
        return q[np.minimum(np.arange(H),len(q)-1)]
    A=np.stack([pad(a[i]) for i in range(n)]);B=np.stack([pad(b[i]) for i in range(n)])
    qmat={w:np.zeros((int(np.ceil((H-1)*dt/w)),n,n),bool) for w in windows}
    for i in range(n):
        for j in range(n):
            if i==j:continue
            q=B[i,:-1]-A[j,:-1];v=B[i,1:]-A[j,1:]-q
            vv=np.einsum('ij,ij->i',v,v)
            t=np.clip(np.divide(-np.einsum('ij,ij->i',q,v),vv,out=np.zeros_like(vv),where=vv>0),0,1)
            d=q+t[:,None]*v
            hit=np.flatnonzero(np.einsum('ij,ij->i',d,d)<diameter**2)
            for w in windows:
                bins=np.unique((hit//round(w/dt)).astype(int))
                qmat[w][bins,i,j]=True
    result=[]
    for w,m in qmat.items():
        counts=[]
        for k,x in enumerate(m):
            _,l=connected_components(csr_matrix(x),directed=True,connection='strong')
            counts.append(dict(start_s=k*w,end_s=(k+1)*w,edges=int(x.sum()),largest_scc=int(np.bincount(l).max())))
        result.append(dict(window_s=w,windows=len(m),union_edges=int(m.any(0).sum()),largest_window_scc=max(x['largest_scc'] for x in counts),median_scc=float(np.median([x['largest_scc'] for x in counts])),window_stats=counts))
    return result,qmat[windows[0]].any(0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('incumbent',type=pathlib.Path);p.add_argument('donor',type=pathlib.Path);args=p.parse_args()
    za,_,stride,A=load(args.incumbent);zb,_,sb,B=load(args.donor)
    assert za['instance_hash']==zb['instance_hash'] and stride==sb
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    d=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    r,union=profile(A,B,d,cfg.dt)
    native=dependencies([x.samples for x in A.values()],[x.samples for x in B.values()],d,cfg.a_max,cfg.dt,stride)
    _,l=connected_components(csr_matrix(union),directed=True,connection='strong')
    print(json.dumps(dict(instance_hash=str(za['instance_hash']),native_exact_match=bool(np.array_equal(union,native)),global_scc=int(np.bincount(l).max()),global_edges=int(union.sum()),results=r)))
