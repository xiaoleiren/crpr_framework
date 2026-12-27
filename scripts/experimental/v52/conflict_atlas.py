"""Localize conflicts between independently slot-realizing complete routes.
These routes are deliberately NOT a feasible joint solution. Classify exact
fine-grid inflated relative-chord contacts; categories are event membership,
not inferred causes. A pair can appear in several categories.
"""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from gate_schedule import prepare,select_schedule,edge_windows,crossing_data
from express_solver import plan

def atlas(file):
    d,cfg,g,cap,stride,cut,order,score=initialize(file,'staggered');n=len(order)
    p=prepare(d,g,cfg,stride,cap);s,_=select_schedule(p,n,cap,time.perf_counter()+10)
    data=crossing_data(g,p[0],cfg);routes={};activity={}
    T=cap*stride+1
    for i,row in enumerate(s['slots']):
        if not row:continue
        win=edge_windows(g,p[0],cfg,cap,row,True,0,data)
        q,_,rc,_=plan(g,i,n,cap,stride,{},cfg,time.perf_counter()+2,*win)
        if q is None:continue
        seq=q.samples;seq=np.concatenate([seq,np.repeat(seq[-1:],T-len(seq),axis=0)])
        routes[i]=seq
        active=np.full(T-1,-1,np.int32)
        for z in row:active[z['tick']*stride:(z['tick']+z['duration'])*stride]=z['gate']
        activity[i]=active
    categories={k:dict(pairs=0,intervals=0) for k in ('both_same_gate','both_different_gate','one_gate_active','neither_gate_active')}
    bins=int(np.ceil(cap*stride*cfg.dt/5))
    adj=[set() for _ in range(bins)];pairs=[]
    rr=(2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9)**2
    for ii,i in enumerate(routes):
        a=routes[i]
        for j in list(routes)[ii+1:]:
            b=routes[j];x=a[:-1]-b[:-1];v=(a[1:]-b[1:])-x;vv=np.sum(v*v,axis=1)
            t=np.clip(np.divide(-np.sum(x*v,axis=1),vv,out=np.zeros(T-1),where=vv>0),0,1)
            hit=np.sum((x+t[:,None]*v)**2,axis=1)<rr
            if not hit.any():continue
            pairs.append([i,j]);c=activity[i];e=activity[j]
            masks=[(c>=0)&(c==e),(c>=0)&(e>=0)&(c!=e),(c>=0)^(e>=0),(c<0)&(e<0)]
            for key,mask in zip(categories,masks):
                count=int(np.sum(hit&mask))
                if count:categories[key]['pairs']+=1;categories[key]['intervals']+=count
            for k in np.unique(np.floor(np.flatnonzero(hit)*cfg.dt/5).astype(int)):adj[k].add((i,j))
    sizes=[]
    for edge in adj:
        comps={i:{i} for i in routes}
        for i,j in edge:
            u=comps[i]|comps[j]
            for k in u:comps[k]=u
        sizes.append(max((len(c) for c in comps.values()),default=0))
    return dict(instance=Path(file).stem,hash=d['instance_hash'],agents=len(routes),pairs=len(pairs),categories=categories,
                windows_s=5,largest_undirected_components=sizes,conflicting_pairs=pairs)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',type=Path,required=True);x=a.parse_args()
    with x.out.open('x') as f:
        for ip in x.files:
            r=atlas(ip);f.write(json.dumps(r)+'\n');f.flush()
            print(r['instance'],r['pairs'],r['categories'],r['largest_undirected_components'],flush=True)
