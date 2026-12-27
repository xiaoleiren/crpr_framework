"""Isolated fixed-event conditional feasibility diagnostics. No 5-second claim."""
import argparse,sys,time,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from region_schedule import model,candidates,decompose
from fragments import plan,clash

def probe(file,gaps,pad,limit=0.3,switch=0):
    d,cfg,g,cap,stride,_,order,score=initialize(file,'staggered');n=len(order)
    m=model(d,g,cfg,stride,cap);out=[]
    for gap in gaps:
        cc=candidates(m,n,cap,gap,pad,time.perf_counter()+10,switch)
        for s in cc[:1]:
            dec=decompose(s,m,g,n,cap,stride,cfg)
            r=dict(instance=Path(file).stem,instance_hash=d['instance_hash'],schedule={k:v for k,v in s.items() if k!='slots'},valid_decomposition=dec is not None)
            if dec is None:out.append(r);continue
            tasks,transits,anchors=dec;book={**transits,**anchors};rows=[]
            # Query against ALL active transit pieces and true endpoint anchors,
            # no other room fragments. Failure is conditional on this schedule.
            for t in tasks:
                q,rc,st,v=plan(g,t,m[5][t.region],book,cfg,stride,time.perf_counter()+limit,back=t.kind=='approach')
                if q is not None and any(clash(q,p,stride,cfg) for p in book.values()):raise RuntimeError('active collision')
                rows.append(dict(key=t.key,kind=t.kind,begin=t.begin,end=t.end,slack=t.end-t.begin-m[3][t.start,t.goal],rc=rc,reason=int(st[4]),votes=[[k,vv] for k,vv in v.items()]))
            r['fragments']=rows;r['total']=len(tasks);r['feasible']=sum(z['rc']>0 for z in rows)
            r['complete_individual_agents']=sum(all(z['rc']>0 for z in rows if z['key'][1]==i) for i in range(n))
            out.append(r)
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--gaps',default='2,3,4');a.add_argument('--pad',type=int,default=2);a.add_argument('--limit',type=float,default=.3);a.add_argument('--switch',type=int,default=0);a.add_argument('--out',type=Path,required=True);x=a.parse_args()
    with x.out.open('x') as f:
        for file in x.files:
            for r in probe(file,[int(k) for k in x.gaps.split(',')],x.pad,x.limit,x.switch):
                f.write(json.dumps(r)+'\n');f.flush();print(r['instance'],r['schedule'],r.get('feasible'),r.get('total'),r.get('complete_individual_agents'),flush=True)
