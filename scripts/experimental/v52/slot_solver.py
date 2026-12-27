"""V52 slot-guided full-path planning with reversible reservation repair.
The gate relaxation is guidance only; accept only original full certificates.
"""
import argparse,json,time,pathlib,sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize,actual_blockers,state_key
from light_support import (native_plan,reverse_graph,ReverseReservationCache,Pool,Route,expand,validate_save)
from gate_schedule import prepare,select_schedule,edge_windows,crossing_data,terminal_admission
from express_solver import plan as resource_plan
from cached_wait import WaitCache

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,mode='slot',slack=4):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d,cfg,graph,cap,stride,cut,base,score=initialize(file,'staggered');n=len(base)
    cutoff=deadline-(1.05 if n>=80 else .68)
    rgraph,perm=reverse_graph(graph,n);rev=ReverseReservationCache(graph,rgraph,perm,cap,stride,cfg)
    pair=Pool(n,cfg,stride);rng=np.random.default_rng(seed)
    routes={};best={};difficulty=np.ones(n);attempts=np.zeros(n,int);seen=set();logs=[];repairs=[]
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,strict_success=False,status='failed',cap_ticks=cap,hard_log=logs,events=repairs)
    schedule=None;windows={};rw={};prep=None;release=np.zeros(n,np.int32);start_due=np.full(n,cap,np.int32)
    if mode in ('slot','track','order','terminal'):
        prep=prepare(d,graph,cfg,stride,cap)
        if prep:
            schedule,trials=select_schedule(prep,n,cap,min(cutoff-.5,t0+1.1))
            r['schedule_trials']=trials
            if schedule:
                r['schedule']=schedule
                gates,_,ev,_=prep;cd=crossing_data(graph,gates,cfg)
                src=np.repeat(np.arange(len(graph[0])),np.diff(graph[1]))
                src2=np.repeat(np.arange(len(rgraph[0])),np.diff(rgraph[1]))
                lookup={(u,v):i for i,(u,v) in enumerate(zip(src2,rgraph[2]))}
                inv=np.array([lookup[perm[v],perm[u]] for u,v in zip(src,graph[2])])
                for i,z in enumerate(schedule['slots']):
                    # Skip unscheduled/late tasks rather than pretend the
                    # relaxation is a certificate or permanently prune paths.
                    if len(z)!=len(ev[i]) or not z or any(a['tick']>a['latest'] for a in z):continue
                    lo,hi=edge_windows(graph,gates,cfg,cap,z,strict=mode=='track',slack=slack,crossings=cd)
                    windows[i]=(lo,hi)
                    l=np.empty_like(lo);h=np.empty_like(hi)
                    l[inv]=cap-hi-graph[3];h[inv]=cap-lo-graph[3]
                    rw[i]=(l,h)
    if schedule and mode=='terminal':
        start_due,release=terminal_admission(prep,schedule,d,cfg,stride,cap)
        r['admission']={'start_due':start_due.tolist(),'goal_release':release.tolist()}
    r['preparation_s']=time.perf_counter()-t0
    order=list(base)
    if schedule:
        # Event deadlines supersede generic length ordering only for crossers;
        # start cut load keeps potential immediate blockers near the front.
        startload=cut[:n].sum(1)
        order=sorted(base,key=lambda i:(0 if startload[i]>=4 else 1 if i in windows else 2,
                          schedule['slots'][i][0]['tick'] if i in windows else -score[i],-score[i],i))
    if mode=='terminal':
        # Give early clearing priority; delay only goals with actual swept
        # contact in the nominal schedule. Goal-late rest states are not
        # irrevocable, and unsuccessful admission constraints are relaxed.
        order=sorted(base,key=lambda i:(0 if start_due[i]<cap else 1,
                  start_due[i] if start_due[i]<cap else -score[i],
                  release[i],-score[i],i))
    cache=WaitCache(cfg,stride,cap,True) if mode=='cached' else None
    def hard(i,fixed,until,limit=.10,back=None,constrained=False):
        if back is None:back=len(logs)%4==3
        t=time.perf_counter();lim=min(until,t+limit); use=constrained and i in windows and mode not in ('order','terminal')
        if use and back:
            vf={j:rev.fixed(p) for j,p in fixed.items()}
            p,st,rc,v=resource_plan(rgraph,i,n,cap,stride,vf,cfg,lim,*rw[i])
            if p is not None:
                ids=perm[p.ids[::-1]];tt=cap-p.ticks[::-1]
                if tt[0]>0:ids=np.r_[ids[0],ids];tt=np.r_[0,tt]
                while len(ids)>2 and ids[-2]==ids[-1]:ids=ids[:-1];tt=tt[:-1]
                p=Route(ids.astype(np.int32),tt.astype(np.int32),expand(graph[0],ids,tt,stride,cfg))
        elif use:p,st,rc,v=resource_plan(graph,i,n,cap,stride,fixed,cfg,lim,*windows[i])
        elif mode=='terminal' and constrained and release[i]>0:
            back=False
            p,st,rc,v=native_plan(graph,i,n,cap,stride,fixed,cfg,lim,sipp=True,release=int(release[i]))
        elif cache is not None and back:
            vf={j:rev.fixed(p) for j,p in fixed.items()}
            p,st,rc,v=cache.plan(rgraph,i,n,vf,lim)
            if p is not None:
                ids=perm[p.ids[::-1]];tt=cap-p.ticks[::-1]
                if tt[0]>0:ids=np.r_[ids[0],ids];tt=np.r_[0,tt]
                while len(ids)>2 and ids[-2]==ids[-1]:ids=ids[:-1];tt=tt[:-1]
                p=Route(ids.astype(np.int32),tt.astype(np.int32),expand(graph[0],ids,tt,stride,cfg))
        elif cache is not None:p,st,rc,v=cache.plan(graph,i,n,fixed,lim)
        elif back:p,st,rc,v=rev.plan(i,n,fixed,lim)
        else:p,st,rc,v=native_plan(graph,i,n,cap,stride,fixed,cfg,lim,sipp=True)
        logs.append(dict(agent=int(i),fixed=len(fixed),reverse=bool(back),constrained=bool(use),rc=int(rc),reason=int(st[4]),expanded=int(st[0]),elapsed_s=time.perf_counter()-t))
        return p,int(rc),np.asarray(v)
    def remember():
        nonlocal best
        if len(routes)>len(best):
            best=routes.copy()
            if progress:pathlib.Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),hard_calls=len(logs))))
    cover=time.perf_counter()+.65*max(0,cutoff-time.perf_counter())
    for k,i in enumerate(order):
        if time.perf_counter()>=cover-.008:break
        remain=max(.004,(cover-time.perf_counter())/(n-k))
        p,rc,_=hard(i,routes,cover,min(.12,remain*.65 if (i in windows and mode not in ('order','terminal')) or (mode=='terminal' and release[i]>0) else remain),constrained=True)
        if p is None and ((i in windows and mode not in ('order','terminal')) or (mode=='terminal' and release[i]>0)):
            p,rc,_=hard(i,routes,cover,min(.07,remain*.35),constrained=False)
        if p is not None:routes[i]=p
        else:difficulty[i]+=1
    r['initial_attempted']=k+1 if order else 0;r['initial_planned']=len(routes);remember()
    seen.add(state_key(routes))
    while len(best)<n and time.perf_counter()<cutoff-.035:
        i=min((a for a in order if a not in routes),key=lambda a:(attempts[a],-difficulty[a],-score[a],a));attempts[i]+=1
        p,rc,v=hard(i,routes,cutoff-.015,.08,constrained=attempts[i]%3==1)
        if p is not None:routes[i]=p;remember();continue
        difficulty[i]=min(20.,difficulty[i]+1)
        keys=list(routes)
        if not keys or time.perf_counter()>=cutoff-.04:continue
        rank=np.array(v,float);critical=np.array([cut[n+a,i] for a in keys]);rank+=critical*(rank.max(initial=0)+1)
        ranked=np.argsort(-rank,kind='stable');k=min(len(keys),2+(attempts[i]-1)%6)
        top=ranked[:min(len(keys),2*k)];chosen=rng.choice(top,k,replace=False);chosen[0]=ranked[0]
        rem=[keys[x] for x in np.unique(chosen)];witness=None;method='vote'
        until=min(cutoff-.02,time.perf_counter()+.15)
        for group in ([keys[ranked[0]]], [keys[x] for x in ranked[:k]], [keys[x] for x in ranked[:max(k,len(keys)//2)]]):
            if time.perf_counter()>until-.008:break
            q,_,_=hard(i,{a:p for a,p in routes.items() if a not in group},until,.045,constrained=False)
            if q is not None:
                bs=actual_blockers(q,routes,pair)
                if len(bs)<=max(k,3):witness=q;rem=bs;method='release';break
        trial={a:p for a,p in routes.items() if a not in rem}
        seq=[i]+sorted(rem,key=lambda a:(-difficulty[a],-score[a],a))
        if witness is not None:trial[i]=witness;seq=seq[1:]
        for j in seq:
            if time.perf_counter()>=cutoff-.015:break
            z,_,_=hard(j,trial,cutoff-.015,.075,constrained=False)
            if z is not None:trial[j]=z
        key=state_key(trial)
        delta=sum(difficulty[a] for a in trial if a not in routes)-sum(difficulty[a] for a in routes if a not in trial)
        ok=len(trial)>len(routes) or (len(trial)==len(routes) and i in trial and key not in seen and delta>=0)
        repairs.append(dict(agent=int(i),method=method,removed=[int(a) for a in rem],before=len(routes),after=len(trial),accepted=bool(ok)))
        if ok:routes=trial;seen.add(key);remember()
    r.update(max_agents_planned=len(best),hard_calls=len(logs),slot_calls=sum(z['constrained'] for z in logs),slot_success=sum(z['constrained'] and z['rc']>0 for z in logs))
    if cache is not None:r['wait_cache']={'hits':int(cache.stats[0]),'misses':int(cache.stats[1])}
    if len(best)==n:
        r['solution_ticks']=max(int(z.ticks[-1]) for z in best.values())
        if r['solution_ticks']<=cap:validate_save(best,graph,d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t0
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['slot','track','control','order','cached','terminal'],default='slot');a.add_argument('--slack',type=int,default=4);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.slack)),flush=True)
