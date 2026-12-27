"""Conditional reachability feedback to the temporal master. A cut is
valid only within the fixed owner/track/graph family. Never infer a hard
cut from collision pairs, a search timeout, or a failed heuristic repair."""
import argparse,json,time,sys,itertools
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'))
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from region_schedule import model,decompose,schedule
from capacity_schedule import pressure,retime,occupancy
from fragments import plan,fast_clash

def query(g,t,m,static,cfg,stride,deadline):
    if time.perf_counter()>=deadline:return None,-2
    p,rc,_,_=plan(g,t,m[5][t.region],static,cfg,stride,min(deadline,time.perf_counter()+.2),back=t.kind in ('approach','transfer'))
    if p is not None and any(fast_clash(p,z,stride,cfg) for z in static.values()):raise RuntimeError('invalid low-level witness')
    return p,rc

def core_cut(g,t,m,s,transits,anchors,cfg,stride,deadline):
    # The same fixed endpoints/times and anchors are retained in every query.
    # Partition removal keeps an exhausted witness; unknown never removes.
    keys=[k for k,p in transits.items() if p.owner!=t.owner and max(p.begin,t.begin)<=min(p.end,t.end)]
    kept=set(keys);calls=0
    def check(group):
        nonlocal calls
        calls+=1
        return query(g,t,m,{**anchors,**{k:transits[k] for k in group}},cfg,stride,deadline)[1]
    if check(kept)!=-1:return None,dict(calls=calls,status='not_reproduced')
    # Greedy group deletion, iterating down to singleton blocks; bounded.
    for size in (max(1,len(keys)//2),max(1,len(keys)//8),1):
        for j in range(0,len(keys),size):
            if time.perf_counter()>=deadline-.005:break
            group=set(keys[j:j+size])&kept
            if group and check(kept-group)==-1:kept-=group
    # A final fresh query certifies exact same restricted subproblem.
    if check(kept)!=-1:return None,dict(calls=calls,status='unverified')
    i=t.owner;j=t.key[2];deps={(k[1],k[2]) for k in kept}
    if j>0:deps.add((i,j-1))
    if j<len(s['slots'][i]):deps.add((i,j))
    cut=tuple((k,s['slots'][k[0]][k[1]]['tick']) for k in sorted(deps))
    return cut,dict(calls=calls,status='verified',task=t.key,core_transits=sorted(kept),cut=cut)

def feedback(g,m,n,cap,stride,cfg,base,deadline,flexible=False,iterations=12):
    log=[];cuts=[];best=None;current=base
    for it in range(iterations):
        if time.perf_counter()>=deadline-.05:break
        dec=decompose(current,m,g,n,cap,stride,cfg)
        if dec is None:raise ValueError('master produced nondecomposable schedule')
        tasks,transits,anchors=dec;static={**transits,**anchors}
        if any(fast_clash(a,b,stride,cfg) for a,b in itertools.combinations(static.values(),2)):raise ValueError('fixed event collision')
        failed=[];unknown=[];paths={}
        for t in tasks:
            p,rc=query(g,t,m,static,cfg,stride,deadline)
            if p is not None:paths[t.key]=p
            elif rc==-1:failed.append(t)
            else:unknown.append(t.key)
        row=dict(iteration=it,pressure=pressure(current,m,n,cap),feasible=len(paths),total=len(tasks),failed=[t.key for t in failed],unknown=unknown,cuts=[],schedule=current)
        log.append(row)
        if best is None or (len(paths),tuple(-z for z in row['pressure']))>(len(best[1]),tuple(-z for z in pressure(best[0],m,n,cap))):best=(current,paths)
        if not failed or unknown:break
        for t in failed[:6]:
            cut,rep=core_cut(g,t,m,current,transits,anchors,cfg,stride,min(deadline,time.perf_counter()+.7))
            row['cuts'].append(rep)
            if cut is not None and cut not in cuts:cuts.append(cut)
        if not row['cuts'] or not cuts:break
        if time.perf_counter()>=deadline-.08:break
        current,rep=retime(base,m,n,cap,min(2.,deadline-time.perf_counter()-.03),True,flexible,cuts,near=True,peak_limit=pressure(base,m,n,cap)[0])
        row['master']=rep
        if current is None:break
    return best,log

def main():
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',required=True);a.add_argument('--budget',type=float,default=30.);x=a.parse_args()
    with open(x.out,'x') as f:
        for file in x.files:
            d,cfg,g,cap,stride,_,order,score=initialize(file,'staggered');n=len(order);m=model(d,g,cfg,stride,cap)
            ss=[schedule(m,n,cap,z,3,5,switch=8) for z in itertools.product((1,-1),repeat=len(m[0]))]
            valid=[s for s in ss if decompose(s,m,g,n,cap,stride,cfg)]
            for base in sorted(valid,key=lambda s:pressure(s,m,n,cap))[:2]:
                # New flexible direction master, compared with identical
                # timing family without capacity objective.
                for capaware in (False,True):
                    q,rep=retime(base,m,n,cap,5.,capaware,True)
                    row=dict(instance=Path(file).stem,hash=d['instance_hash'],orientation=base['firsts'],type='flex_master',capacity=capaware,report=rep,schedule=q,pressure=pressure(q,m,n,cap) if q else None,valid=decompose(q,m,g,n,cap,stride,cfg) is not None if q else False)
                    f.write(json.dumps(row)+'\n');f.flush();print(row['instance'],row['orientation'],capaware,rep,row['pressure'],flush=True)
                t=time.perf_counter();best,log=feedback(g,m,n,cap,stride,cfg,base,t+x.budget,True)
                row=dict(instance=Path(file).stem,hash=d['instance_hash'],type='feedback',elapsed_s=time.perf_counter()-t,orientation=base['firsts'],iterations=log,best_schedule=best[0] if best else None,best_feasible=len(best[1]) if best else 0)
                f.write(json.dumps(row)+'\n');f.flush();print(row['instance'],row['orientation'],'feedback',[(z['feasible'],z['total'],len(z['cuts'])) for z in log],flush=True)
if __name__=='__main__':main()
