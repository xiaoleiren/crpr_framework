"""Offline anchor-matched local crossover: only cut at common rest states.
A splice inherits parent obstacle and analytic primitive validity. It still
requires cross-agent collision testing; a positive pair certificate is not
an end-to-end solver result.
"""
import argparse,json,pathlib,itertools,time
import numpy as np
from spatial_donor import load
from solver import CRPRConfig,_load_config,strict_certificate,pad
from bundle_analysis import lib

def main():
    ap=argparse.ArgumentParser();ap.add_argument('a',type=pathlib.Path);ap.add_argument('b',type=pathlib.Path);args=ap.parse_args()
    za,na,stride,A=load(args.a);zb,nb,sb,B=load(args.b)
    assert za['instance_hash']==zb['instance_hash'] and stride==sb
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    d=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    for i in A:
        a,b=A[i],B[i];h=max(len(a.samples),len(b.samples))
        x=a.samples[np.minimum(np.arange(h),len(a.samples)-1)];y=b.samples[np.minimum(np.arange(h),len(b.samples)-1)]
        if np.array_equal(x,y):continue
        # Add the common padded terminal hold state, along with all simultaneous
        # matching primitive junctions (analytic velocity zero).
        common=[0,h-1]
        for t in np.intersect1d(a.ticks,b.ticks):
            k=int(t)*stride
            if np.linalg.norm(x[k]-y[k])<=1e-10:common.append(k)
        common=sorted(set(common));seen=set();r=[]
        for l,u in itertools.combinations(common,2):
            mixed=x.copy();mixed[l:u+1]=y[l:u+1]
            if np.array_equal(x,mixed) or np.array_equal(y,mixed):continue
            key=mixed.tobytes()
            if key in seen:continue
            seen.add(key)
            t0=time.perf_counter()
            collisions=[j for j in A if j!=i and lib.route_conflict(np.ascontiguousarray(mixed),len(mixed),A[j].samples,len(A[j].samples),d,cfg.a_max,cfg.dt,stride)]
            result=dict(robot=i,start_s=l*cfg.dt,end_s=u*cfg.dt,colliding_agents=collisions,search_s=time.perf_counter()-t0)
            if not collisions:
                goal=x[-1];get_len=lambda z:float(np.linalg.norm(np.diff(z,axis=0),axis=1).sum())
                def arrival(z):
                    bad=np.flatnonzero(np.linalg.norm(z-goal,axis=1)>1e-9)
                    return (max(bad)+1)*cfg.dt if len(bad) else 0.
                # Independent pair certificate; spatial and speed/acceleration
                # checks inherited from rest-anchored primitive subsequences.
                pair=strict_certificate(pad([mixed if j==i else A[j].samples for j in A]),cfg)['continuous_pair_certificate']
                result.update(pair_certificate=pair,length_delta_m=get_len(mixed)-get_len(x),arrival_delta_s=arrival(mixed)-arrival(x))
            r.append(result)
        print(json.dumps(dict(robot=i,common_anchors=len(common),interior_common=len(common)-2,candidates=r)),flush=True)
if __name__=='__main__':main()
