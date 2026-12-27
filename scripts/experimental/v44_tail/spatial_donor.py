"""Counterfactual: can a blocked guide route be reused if its *timing* is freed?
One fixed alternative path per robot, same frozen parent pair. This is an
offline single-move diagnostic, not end-to-end planner success.
"""
import argparse,json,math,pathlib,time
import numpy as np
from solver import Route,native_plan,strict_certificate,pad,CRPRConfig,_load_config
from bundle_analysis import dependencies

def load(p):
    z=np.load(p);off=z['primitive_offsets'];nodes=z['nodes'];stride=int(z['stride'])
    if bool(z['reverse']):raise ValueError('reverse parent unsupported')
    routes={}
    for i in range(len(off)-1):
        ix=z['primitive_nodes'][off[i]:off[i+1]];t=z['primitive_ticks'][off[i]:off[i+1]]
        routes[i]=Route(ix,t,np.ascontiguousarray(z['paths'][i,:int(t[-1])*stride+1]))
    return z,nodes,stride,routes

def restricted_graph(nodes,route,cfg,stride):
    # Remove original waits, preserve every spatial waypoint in order.
    ids=route.ids[np.r_[True,route.ids[1:]!=route.ids[:-1]]]
    coords=nodes[ids]
    # Explicit occurrence-nodes avoid unintended shortcuts between recurring vertices.
    m=len(coords)
    if m<2:raise ValueError('zero-length route')
    permutation=np.r_[0,m-1,np.arange(1,m-1)]
    inverse=np.argsort(permutation)
    xy=np.ascontiguousarray(coords[permutation])
    edges=np.stack([inverse[:-1],inverse[1:]],1)
    edges=np.concatenate([edges,edges[:,::-1]])
    edges=edges[np.lexsort((edges[:,1],edges[:,0]))]
    l=np.linalg.norm(xy[edges[:,0]]-xy[edges[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(l*cfg.a_max))
    tr=v/cfg.a_max;T=2*tr+np.divide(np.maximum(0,l-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    du=np.maximum(1,np.ceil(T/(stride*cfg.dt)-1e-12)).astype(np.int32)
    off=np.r_[0,np.cumsum(np.bincount(edges[:,0],minlength=m))].astype(np.int32)
    return xy,off,np.ascontiguousarray(edges[:,1],dtype=np.int32),du

def main():
    ap=argparse.ArgumentParser();ap.add_argument('incumbent',type=pathlib.Path);ap.add_argument('guide',type=pathlib.Path);a=ap.parse_args()
    za,na,stride,A=load(a.incumbent);zb,nb,sb,B=load(a.guide)
    if za['instance_hash']!=zb['instance_hash'] or stride!=sb:raise ValueError('different instances')
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    d=dependencies([r.samples for r in A.values()],[r.samples for r in B.values()],2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9,cfg.a_max,cfg.dt,stride)
    cap=max(int(r.ticks[-1]) for r in list(A.values())+list(B.values()))*2
    for i in range(len(A)):
        if not d[i].any():continue
        graph=restricted_graph(nb,B[i],cfg,stride);fixed={j:r for j,r in A.items() if j!=i}
        t0=time.perf_counter();p,st,code,votes=native_plan(graph,0,1,cap,stride,fixed,cfg,time.perf_counter()+.15,sipp=True)
        result=dict(robot=i,blocked_raw_swap=True,blockers=int(d[i].sum()),status=int(code),search_s=time.perf_counter()-t0,cap_ticks=cap,budget_s=.15)
        if p is not None:
            mixed=pad([p.samples if j==i else r.samples for j,r in A.items()])
            result.update(pair_certificate=strict_certificate(mixed,cfg)['continuous_pair_certificate'],arrival_ticks=int(p.ticks[-1]),original_ticks=int(A[i].ticks[-1]),
              donor_ticks=int(B[i].ticks[-1]),route_length_m=float(np.linalg.norm(np.diff(p.samples,axis=0),axis=1).sum()),incumbent_length_m=float(np.linalg.norm(np.diff(A[i].samples,axis=0),axis=1).sum()))
        print(json.dumps(result),flush=True)
if __name__=='__main__':main()
