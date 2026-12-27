"""Diagnostic, no formal time or success claim. Exact pair predicates on
individual witnesses; reports topology and temporal/room occupancy."""
import argparse,json,sys,time,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'))
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from region_schedule import model,decompose,schedule
from capacity_schedule import occupancy,pressure,batched,retime,target
from fragments import plan,fast_clash
def inspect(file,full=False):
    d,cfg,g,cap,stride,_,order,score=initialize(file,'staggered');n=len(order);m=model(d,g,cfg,stride,cap)
    base=[schedule(m,n,cap,ss,3,5,switch=8) for ss in itertools.product((1,-1),repeat=len(m[0]))]
    batch=[batched(m,n,cap,ss,3,5,8,B) for B in (8,12,16) for ss in itertools.product((1,-1),repeat=len(m[0]))]
    cc=base+batch
    feasible=[s for s in cc if decompose(s,m,g,n,cap,stride,cfg)]
    best=min(feasible,key=lambda s:(pressure(s,m,n,cap),s['last_event_tick']))
    b0=min(base,key=lambda s:(s['missing_events'],s['late_ticks'],s['last_event_tick']))
    for iscap in (False,True):
        q,rep=retime(best,m,n,cap,5.,iscap)
        if q is not None:q['cp_diagnostic']=rep;cc.append(q)
        else:yield dict(instance=Path(file).stem,method='cp_capacity' if iscap else 'cp_time',cp_diagnostic=rep)
    for s in cc:
        dec=decompose(s,m,g,n,cap,stride,cfg)
        occ=occupancy(s,m,n,cap)
        row=dict(instance=Path(file).stem,hash=d['instance_hash'],schedule=s,default=s is b0,valid_decomposition=dec is not None,endpoint_max=target(m,n).tolist(),peaks=occ.max(1).tolist() if occ is not None else None,pressure=pressure(s,m,n,cap))
        if dec is not None and (full and (s in base or s is best or 'cp_diagnostic' in s)):
            tasks,transits,anchors=dec;book={**transits,**anchors};pieces={};rcs={}
            for t in tasks:
                q,rc,_,_=plan(g,t,m[5][t.region],book,cfg,stride,time.perf_counter()+.2,t.kind in ('approach','transfer'))
                if q is not None and any(fast_clash(q,p,stride,cfg) for p in book.values()):raise ValueError('bad conditional path')
                rcs[t.key]=rc
                if q is not None:pieces[t.key]=q
            adj={k:set() for k in pieces}
            for a,b in itertools.combinations(pieces,2):
                if fast_clash(pieces[a],pieces[b],stride,cfg):adj[a].add(b);adj[b].add(a)
            unseen=set(adj);sizes=[]
            while unseen:
                start=unseen.pop();stack=[start];c=1
                while stack:
                    z=stack.pop();more=adj[z]&unseen;unseen-=more;stack.extend(more);c+=len(more)
                sizes.append(c)
            row.update(total_fragments=len(tasks),individual_feasible=len(pieces),unknown=sum(rc==-2 for rc in rcs.values()),pairs=sum(map(len,adj.values()))//2,components=sorted(sizes,reverse=True),conflicting_by_room=[sum(len(adj.get(t.key,())) for t in tasks if t.region==r) for r in range(len(m[0])+1)],failed=[k for k,v in rcs.items() if v<=0])
        yield row
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',required=True);a.add_argument('--full',action='store_true');x=a.parse_args()
    with open(x.out,'x') as f:
        for file in x.files:
            for r in inspect(file,x.full):
                f.write(json.dumps(r)+'\n');f.flush()
                s=r.get('schedule',{});print(r['instance'],s.get('firsts'),s.get('batch'),s.get('method'),r.get('valid_decomposition'),r.get('peaks'),r.get('individual_feasible'),r.get('pairs'),r.get('components',[])[:3],flush=True)
