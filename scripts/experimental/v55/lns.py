"""V55 witness-conditioned, complete-route LNS. Joint choice is of
TIMED paths, not separately pair-retimable geometries. A transaction only
commits after every removed owner has a path and the global set is safe.
"""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from witness_compress import initialize,make_route,score,save_raw,load_raw,Pool,native_plan,reverse_graph,ReverseReservationCache,SerialWitness,pack_moves,validate_save

def improve(routes,g,cfg,stride,original_cap,deadline,seed=0,mode='guided',on_update=None,stop_at_horizon=False):
    n=len(routes);rng=np.random.default_rng(seed);pair=Pool(n,cfg,stride);base=score(routes)
    static={};calls=0;attempts=0;accepted=0;group_success=0;fail=0;history=[];best=routes.copy();current=routes.copy();bestscore=score(best);curscore=bestscore
    stall=0;size_list=[2,3,4,5,6,8,10];lastlog=0;start=time.perf_counter();max_h=base[0]
    # Fixed graph; unrestricted routes are heuristics for neighborhood proposals.
    for i in range(n):
        p,_,_,_=native_plan(g,i,n,max_h,stride,{},cfg,min(deadline,time.perf_counter()+.025),sipp=True)
        if p is not None:static[i]=p
    static_ticks=np.array([int(static[i].ticks[-1]) if i in static else 0 for i in range(n)])
    events=[]
    def plan(i,book,cap,limit=.15):
        nonlocal calls
        calls+=1
        if time.perf_counter()>=deadline-.004:return None,np.zeros(len(book))
        p,_,rc,v=native_plan(g,i,n,int(cap),stride,book,cfg,min(deadline,time.perf_counter()+limit),sipp=True)
        return p,v
    def do_update(tag):
        now=time.perf_counter()-start
        rec=dict(elapsed_s=now,score=bestscore,current=curscore,iterations=attempts,accepted=accepted,calls=calls,group_success=group_success,fail=fail,tag=tag)
        history.append(rec);print(json.dumps(rec),flush=True)
        if on_update:on_update(best,rec)
    do_update('initial')
    # First an inexpensive per-owner compression warm start, shared by both
    # destroy policies. Replanning can change arbitrary geometry on this graph.
    for sweep in range(3):
        for i in sorted(current,key=lambda i:-current[i].ticks[-1]):
            if time.perf_counter()>=deadline-.015:break
            book={j:p for j,p in current.items() if j!=i};q,v=plan(i,book,int(current[i].ticks[-1])-1,.16)
            if q is not None and not any(pair.conflict(q,p) for p in book.values()):
                current[i]=q;curscore=score(current);accepted+=1
                if curscore<bestscore:best=current.copy();bestscore=curscore
            attempts+=1
        do_update('single_sweep')
        if stop_at_horizon and bestscore[0]<=original_cap:return best,dict(base=base,best=bestscore,history=history,iterations=attempts,accepted=accepted,calls=calls,group_success=group_success,events=events)
    while time.perf_counter()<deadline-.015:
        attempts+=1;stall+=1
        if stop_at_horizon and bestscore[0]<=original_cap:break
        a=np.array([int(current[i].ticks[-1]) for i in range(n)]);delay=np.maximum(0,a-static_ticks)
        # Late finishers dominate; random seeds sometimes release early paths.
        if attempts%5<3:rank=np.argsort(-a)[:max(1,min(n,4))];i=int(rng.choice(rank))
        elif attempts%5==3:rank=np.argsort(-delay)[:min(n,12)];i=int(rng.choice(rank))
        else:i=int(rng.integers(n))
        k=min(n, size_list[(attempts//7)%len(size_list)])
        if stall>250:k=min(n, max(k,8))
        if mode=='single':k=1
        if mode=='guided' and i in static:
            # Actual conflict with a temporal proposal, not collision count of
            # an independently chosen full geometry. Votes are advisory only.
            q=static[i];hit=[j for j in current if j!=i and pair.conflict(q,current[j])]
            # When early nominal paths conflict with many owners, sample them
            # rather than assume the entire conflict graph is a valid closure.
            hit=np.array(hit,np.int32);rng.shuffle(hit)
            # Prioritize owner delays; avoid deterministically repeating groups.
            if len(hit)>0 and attempts%3==0:hit=hit[np.argsort(-delay[hit],kind='stable')]
            group=[i]+hit[:k-1].tolist()
            if len(group)<k:
                group+=rng.choice([j for j in current if j not in group],k-len(group),replace=False).tolist()
        else:group=[i]+rng.choice([j for j in current if j!=i],k-1,replace=False).tolist()
        if attempts%3==0 and k>1:seq=[i]+sorted(group[1:],key=lambda j:-a[j])
        else:seq=group.copy();rng.shuffle(seq)
        book={j:p for j,p in current.items() if j not in group};trial=book.copy()
        # Fix all exterior paths. Only the group may change, and all owners
        # remain mandatory at transaction commit. No collision can be hidden.
        H=curscore[0]
        target=H-1 if all(a[j]<H for j in book) else H
        # Allow temporary plateau/diversification within the current makespan.
        target=max(original_cap,target) if H>original_cap else target
        for j in seq:
            if time.perf_counter()>=deadline-.006:break
            q,v=plan(j,trial,target,.10 if H<300 else .18)
            if q is None:break
            trial[j]=q
        if len(trial)!=n:fail+=1;continue
        group_success+=1;new=score(trial)
        # At a plateau, occasional bounded sum-arrival worsening may expose
        # compatibility alternatives. Never worsen the best incumbent.
        allow=(new<curscore or (new[0]==curscore[0] and stall>80 and rng.random()<.035 and new[1]<=curscore[1]+25))
        if allow and all(not pair.conflict(trial[j],trial[l]) for j in group for l in trial if l!=j):
            current=trial;curscore=new;accepted+=1
            if new<bestscore:
                old=bestscore;best=current.copy();bestscore=new;stall=0
                if len(events)<2000:events.append(dict(iteration=attempts,elapsed_s=time.perf_counter()-start,owners=group,from_score=old,to_score=new))
                if new[0]<old[0] or time.perf_counter()-start-lastlog>10:
                    do_update('improved');lastlog=time.perf_counter()-start
        if stall>500:
            current=best.copy();curscore=bestscore;stall=0
        if time.perf_counter()-start-lastlog>15:do_update('periodic');lastlog=time.perf_counter()-start
    do_update('final')
    return best,dict(base=base,best=bestscore,history=history,iterations=attempts,accepted=accepted,calls=calls,group_success=group_success,failed_groups=fail,events=events)

def run(file,out,budget,seed,mode,witness=None,stop_at_horizon=False,construction_seed=None,absolute_deadline=None):
    t=time.perf_counter();deadline=min(t+budget,absolute_deadline) if absolute_deadline is not None else t+budget;out.mkdir(parents=True,exist_ok=False);d,cfg,g,H,stride,_,order,_=initialize(file,'staggered')
    n=len(order);r=dict(instance=Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,budget=budget,original_cap=H,warm_start=witness is not None,strict_success=False)
    if witness:
        routes=load_raw(witness,g,d,cfg,stride)
    else:
        builder=SerialWitness(g,n,cfg,order,seed if construction_seed is None else construction_seed);moves=None;attempts=[];r['construction_seed']=seed if construction_seed is None else construction_seed
        construction_end=min(deadline-1.5,t+min(35.,budget*.45))
        while time.perf_counter()<construction_end:
            moves,row=builder.build(min(construction_end,time.perf_counter()+25),max_actions=2500);attempts.append(row)
            if moves is not None:break
        r['construction']=attempts
        if moves is None:r.update(status='NO_COMPLETE_WITNESS',elapsed_s=time.perf_counter()-t);(out/'summary.json').write_text(json.dumps(r,indent=2));return r
        try:routes=pack_moves(g,n,cfg,stride,moves,deadline-1.2)
        except TimeoutError:
            r.update(status='PACKING_TIMEOUT',elapsed_s=time.perf_counter()-t);(out/'summary.json').write_text(json.dumps(r,indent=2));return r
        save_raw(routes,g,d,cfg,stride,out/'seed.npz')
    pair=Pool(n,cfg,stride)
    if len(routes)!=n or any(routes[i].ids[0]!=i or routes[i].ids[-1]!=i+n for i in range(n)) or any(pair.conflict(routes[i],routes[j]) for i in range(n) for j in range(i)):raise ValueError('invalid witness')
    r['seed_s']=time.perf_counter()-t;r['seed_score']=score(routes)
    def update(best,rec):
        (out/'progress.json').write_text(json.dumps(rec));
        # Persist only horizon improvements and final (not every iteration).
        if rec['tag'] in ('initial','final') or rec['score'][0]<=H and not (out/'within_H.npz').exists():
            save_raw(best,g,d,cfg,stride,out/('within_H.npz' if rec['score'][0]<=H else 'best.npz'))
    routes,rep=improve(routes,g,cfg,stride,H,deadline-1.15,seed,mode,update,stop_at_horizon);r['lns']=rep
    save_raw(routes,g,d,cfg,stride,out/'best.npz');r['status']='OVER_H_COMPLETE_DIAGNOSTIC'
    if score(routes)[0]<=H:
        validate_save(routes,g,d,cfg,stride,deadline,str(out/'strict.npz'),r)
        if not r['strict_success']:r['status']='WITHIN_H_UNVERIFIED_OR_TIMEOUT'
    r['elapsed_s']=time.perf_counter()-t;(out/'summary.json').write_text(json.dumps(r,indent=2));return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--out',type=Path,required=True);a.add_argument('--witness');a.add_argument('--budget',type=float,default=60);a.add_argument('--seed',type=int,default=0);a.add_argument('--mode',choices=['guided','random','single'],default='random');a.add_argument('--stop-at-horizon',action='store_true');a.add_argument('--construction-seed',type=int);a.add_argument('--absolute-deadline',type=float);x=a.parse_args();r=run(x.file,x.out,x.budget,x.seed,x.mode,x.witness,x.stop_at_horizon,x.construction_seed,x.absolute_deadline);print(json.dumps({k:v for k,v in r.items() if k!='lns'}),flush=True)
