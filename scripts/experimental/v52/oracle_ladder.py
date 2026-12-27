"""Offline discriminating diagnostic; not a benchmark solver.
Measure whether nominal event slots are individually realizable and then
whether they survive incremental complete-path reservations. No 5 s claim.
"""
from pathlib import Path
import argparse,json,time,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import native_plan,Pool
from gate_schedule import prepare,select_schedule,edge_windows,crossing_data
from express_solver import plan

def probe(file,limit=3.):
    d,cfg,graph,cap,stride,cut,base,score=initialize(file,'staggered');n=len(base)
    p=prepare(d,graph,cfg,stride,cap)
    s,trials=select_schedule(p,n,cap,time.perf_counter()+10)
    cd=crossing_data(graph,p[0],cfg)
    rows=[];solo={}
    for i in range(n):
        z=s['slots'][i]
        if not z:continue
        row={'agent':i,'events':len(z)}
        for name,strict,slack in [('exact',True,0),('flex',False,4)]:
            win=edge_windows(graph,p[0],cfg,cap,z,strict,slack,cd)
            q,st,rc,votes=plan(graph,i,n,cap,stride,{},cfg,time.perf_counter()+limit,*win)
            row[name+'_rc']=int(rc);row[name+'_reason']=int(st[4])
            if name=='exact' and q is not None:solo[i]=q
        rows.append(row)
    pair=Pool(n,cfg,stride);conflict=[]
    keys=list(solo)
    for j,i in enumerate(keys):
        for k in keys[j+1:]:
            if pair.conflict(solo[i],solo[k]):conflict.append([i,k])
    # Full trajectory reservations, not just portal transit. Give each
    # request a generous separate bound to separate timing from structure.
    order=sorted(range(n),key=lambda i:(s['slots'][i][0]['tick'] if s['slots'][i] else cap,-score[i]))
    fixed={};seq=[]
    for i in order:
        z=s['slots'][i]
        win=edge_windows(graph,p[0],cfg,cap,z,False,4,cd)
        q,st,rc,_=plan(graph,i,n,cap,stride,fixed,cfg,time.perf_counter()+limit,*win)
        seq.append(dict(agent=i,rc=int(rc),reason=int(st[4]),fixed=len(fixed),events=len(z)))
        if q is not None:fixed[i]=q
    return dict(instance=Path(file).stem,instance_hash=d['instance_hash'],cap=cap,scheduled_agents=len(rows),scheduled_events=sum(x['events'] for x in rows),
                schedule={k:v for k,v in s.items() if k!='slots'},solo=rows,solo_exact_pair_conflicts=conflict,sequential=seq,planned=len(fixed),per_request_limit=limit)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',type=Path,required=True);a.add_argument('--limit',type=float,default=1.);x=a.parse_args()
    with x.out.open('x') as f:
        for ip in x.files:
            r=probe(ip,x.limit);f.write(json.dumps(r)+'\n');f.flush()
            print(r['instance'],r['scheduled_agents'],sum(x['exact_rc']>0 for x in r['solo']),sum(x['flex_rc']>0 for x in r['solo']),len(r['solo_exact_pair_conflicts']),r['planned'],flush=True)
