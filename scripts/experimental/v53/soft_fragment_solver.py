"""All-piece conflict descent + bounded fragment LNS.
All conditional pieces remain present. Conflicting states are diagnostics
only; no complete solution is counted until every conflict is removed and
the joined full paths pass the unchanged strict verifier.
"""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import validate_save
from region_schedule import model,candidates,decompose,schedule
from fragments import plan,fast_clash,assemble
from collections import Counter

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,
          mode='descent',gap=3,pad=5,switch=8,orientation=None,variant=0):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d,cfg,g,cap,stride,_,base,score=initialize(file,'staggered');n=len(base)
    cutoff=deadline-(1.05 if n>=80 else .68);rng=np.random.default_rng(seed)
    m=model(d,g,cfg,stride,cap)
    r=dict(instance=Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,strict_success=False,status='failed',cap_ticks=cap,hard_log=[],events=[])
    if m is None:return r
    cc=candidates(m,n,cap,gap,pad,min(cutoff-.2,t0+1.2),switch) if orientation is None else [schedule(m,n,cap,orientation,gap,pad,switch=switch)]
    chosen=None
    for s in cc:
        dec=decompose(s,m,g,n,cap,stride,cfg)
        if dec is not None:chosen=s,dec;break
    if chosen is None:r.update(status='no_schedule',max_agents_planned=0,elapsed_s=time.perf_counter()-t0);return r
    s,(tasks,transits,anchors)=chosen;r['schedule']=s
    static={**transits,**anchors};T={t.key:t for t in tasks};D=m[3];log=r['hard_log']
    ss=list(static.values())
    if any(fast_clash(p,q,stride,cfg) for i,p in enumerate(ss) for q in ss[i+1:]):
        r.update(status='fixed_conflict',max_agents_planned=0,elapsed_s=time.perf_counter()-t0);return r
    slack={t.key:t.end-t.begin-D[t.start,t.goal] for t in tasks}
    order=sorted(T,key=lambda k:(slack[k],T[k].kind=='local',-score[T[k].owner],T[k].begin,k))
    def hard(k,fixed,limit=.09,back=None,until=None):
        t=T[k];now=time.perf_counter()
        if back is None:back=t.kind in ('approach','transfer')
        q,rc,st,v=plan(g,t,m[5][t.region],{**static,**fixed},cfg,stride,min(until if until else cutoff,now+limit),back)
        log.append(dict(key=k,rc=rc,reason=int(st[4]),expanded=int(st[0]),fixed=len(fixed),reverse=bool(back),elapsed_s=time.perf_counter()-now))
        return q,rc,v
    def adj_of(routes):
        adj={k:set() for k in routes};keys=list(routes)
        for i,k in enumerate(keys):
            for j in keys[i+1:]:
                if fast_clash(routes[k],routes[j],stride,cfg):adj[k].add(j);adj[j].add(k)
        return adj
    def count(adj):return sum(map(len,adj.values()))//2
    def replace(k,q,routes,adj):
        for a in list(adj[k]):adj[a].remove(k)
        adj[k].clear();routes[k]=q
        for a,p in routes.items():
            if a!=k and fast_clash(q,p,stride,cfg):adj[k].add(a);adj[a].add(k)
    # Sequential priority first, fill failed pieces with individual witnesses.
    # Never present conflicted paths as feasible. A missing solo piece is an
    # unfulfilled fixed-schedule task and the descent cannot solve it.
    routes={};missing=[];r['preparation_s']=time.perf_counter()-t0
    init_end=time.perf_counter()+.55*max(0,cutoff-time.perf_counter())
    for j,k in enumerate(order):
        if time.perf_counter()>=init_end-.005:missing.extend(order[j:]);break
        lim=min(.12,max(.004,(init_end-time.perf_counter())/(len(order)-j)))
        q,rc,_=hard(k,routes,lim,until=init_end)
        if q is not None:routes[k]=q
        else:missing.append(k)
    r['initial_hard_fragments']=len(routes)
    for j,k in enumerate(missing):
        if time.perf_counter()>=cutoff-.025:break
        q,rc,_=hard(k,{},min(.14,max(.008,(cutoff-time.perf_counter())/(len(missing)-j+2))))
        if q is not None:routes[k]=q
        elif rc==-1:
            q,rc,_=hard(k,{},.10,back=T[k].kind not in ('approach','transfer'))
            if q is not None:routes[k]=q
    if len(routes)!=len(T):
        r.update(status='incomplete_conditional_pieces',total_fragments=len(T),generated_fragments=len(routes),missing=[k for k in T if k not in routes],elapsed_s=time.perf_counter()-t0,max_agents_planned=0);return r
    adj=adj_of(routes);initial=count(adj);best=initial;best_routes=routes.copy();attempt=Counter();r['initial_conflicts']=initial
    def remember():
        nonlocal best,best_routes
        c=count(adj)
        if c<best:best=c;best_routes=routes.copy()
        if progress:Path(progress).write_text(json.dumps(dict(best_conflicting_pairs=best,conflicting_pairs=c,total_fragments=len(T),calls=len(log))))
    remember()
    it=0;stall=0;seen=set()
    while best>0 and time.perf_counter()<cutoff-.02:
        it+=1
        bad=[k for k in T if adj[k]]
        if not bad:break
        # Avoid spending all time at a single high degree vertex.
        k=min(bad,key=lambda a:(attempt[a]//3,-len(adj[a]),attempt[a],slack[a],a));attempt[k]+=1
        old=set(adj[k]);current=count(adj)
        q,rc,v=hard(k,{a:p for a,p in routes.items() if a!=k},.060,back=bool(attempt[k]%2))
        if q is None:
            # Release the most influential CURRENT incompatibilities first.
            # Other present pieces, as well as all transit events, stay hard.
            rank=sorted(old,key=lambda a:(-v.get(a,0),-len(adj[a]),slack[a],a))
            for size in sorted(set([1,min(len(rank),3),len(rank)])):
                if time.perf_counter()>cutoff-.02:break
                released=set(rank[:size])|{k}
                z,_,_=hard(k,{a:p for a,p in routes.items() if a not in released},.045,back=bool(attempt[k]%2))
                if z is not None:
                    q=z;break
        accept=False;method='single'
        if q is not None:
            nb={a for a,p in routes.items() if a!=k and fast_clash(q,p,stride,cfg)}
            sig=(k,q.ids.tobytes(),q.ticks.tobytes(),tuple(sorted(nb)))
            if len(nb)<len(old) or (len(nb)==len(old) and sig not in seen and attempt[k]%3==0):
                replace(k,q,routes,adj);seen.add(sig);accept=True
        if not accept and (mode=='descent' and it%3==0 or mode=='lns' and it%2==0):
            # Replan a connected collision neighbourhood jointly, keeping
            # original paths as provisional fallback (not safe commitments).
            group={k};front=set(adj[k]);size=min(5+stall//8,12)
            while len(group)<size and front:
                a=max(front,key=lambda z:(len(adj[z]&group),len(adj[z]),rng.random()))
                group.add(a);front=(front|adj[a])-group
            trial={a:p for a,p in routes.items() if a not in group}
            seq=sorted(group,key=lambda a:(slack[a],-len(adj[a]),a))
            if it%4==0:seq=list(reversed(seq))
            for a in seq:
                if time.perf_counter()>cutoff-.02:break
                z,_,_=hard(a,trial,.055,back=bool(it%2)^(T[a].kind in ('approach','transfer')))
                trial[a]=z if z is not None else routes[a]
            for a in group:
                if a not in trial:trial[a]=routes[a]
            # evaluate changed edges incrementally, not every pair
            cost=current
            for a in group:
                cost-=sum(1 for b in adj[a] if b not in group or a<b)
            for a in group:
                cost+=sum(fast_clash(trial[a],trial[b],stride,cfg) for b in trial if b not in group or a<b)
            if cost<=current and (cost<current or it%4==0):
                for a in group:
                    if trial[a] is not routes[a]:replace(a,trial[a],routes,adj)
                accept=True;method='joint'
        if count(adj)<current:stall=0
        else:stall+=1
        r['events'].append(dict(iteration=it,key=k,before=current,after=count(adj),accepted=bool(accept),method=method))
        remember()
    r.update(total_fragments=len(T),generated_fragments=len(routes),best_conflicting_pairs=best,iterations=it,max_agents_planned=0,hard_calls=len(log))
    if best==0:
        joined=assemble(n,tasks,transits,best_routes,g,cfg,stride,cap)
        r['solution_ticks']=max(int(p.ticks[-1]) for p in joined.values())
        if len(joined)==n and r['solution_ticks']<=cap:
            r['max_agents_planned']=n;validate_save(joined,g,d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t0
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['descent','lns','single'],default='descent');a.add_argument('--gap',type=int,default=3);a.add_argument('--pad',type=int,default=5);a.add_argument('--switch',type=int,default=8);a.add_argument('--variant',type=int,default=0);a.add_argument('--orientation',nargs=2,type=int);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.gap,x.pad,x.switch,x.orientation,x.variant)),flush=True)
