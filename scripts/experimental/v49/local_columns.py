"""Exact local column selection using actual collision witnesses and
motion-safe suffix delay variants. No frozen robot is removed globally."""
from pool_solver import *
def local_columns(graph,cfg,stride,cap,best,archive,deadline,seed,log,n):
    rng=np.random.default_rng(seed);helper=Pool(n,cfg,stride)
    chosen=best.copy();missing=[i for i in range(n) if i not in best]
    # Cache conflicts with incumbent (once per candidate).
    for i in missing:
        if time.perf_counter()>deadline-.06:break
        col=[p for a,p in archive if a==i]
        if not col:continue
        info=[]
        for p in col:
            bad=[j for j,q in chosen.items() if helper.conflict(p,q)]
            info.append((len(bad),int(p.ticks[-1]),p,bad))
        info.sort(key=lambda v:(v[0],v[1]))
        for _,__,p,bad in info[:6]:
            if time.perf_counter()>deadline-.06:break
            group={i,*bad}
            if len(group)>8:continue
            fixed={j:q for j,q in chosen.items() if j not in group}
            options=Pool(n,cfg,stride)
            def add(a,q):
                if q is None or time.perf_counter()>deadline-.035:return False
                if any(options.conflict(q,o) for o in fixed.values()):return False
                options.add(a,q);return True
            # Full route candidates already seen in earlier search rounds.
            for a in sorted(group):
                if a in chosen:add(a,chosen[a])
                matches=[q for x,q in archive if x==a]
                for q in matches[-12:]:add(a,q)
                q,*_=native_plan(graph,a,n,cap,stride,fixed,cfg,min(deadline-.04,time.perf_counter()+.065),sipp=True)
                add(a,q)
            # Generate timed variants by waiting at an existing rest waypoint.
            # Only collision-free columns relative to fixed trajectories survive.
            for a in sorted(group):
                original=list(options.by[a])[:4]
                if not original and a==i:original=[]
                bases=[options.routes[k] for k in original]
                if a==i:bases.append(p)
                for q in bases:
                    if time.perf_counter()>deadline-.06:break
                    points=list(range(len(q.ids)-1))
                    if len(points)>5:points=list(np.unique(np.linspace(0,len(q.ids)-2,5,dtype=int)))
                    for k in points:
                        for delay in (1,2,4,8,12,20):
                            if time.perf_counter()>deadline-.055:break
                            if q.ticks[-1]+delay>cap:continue
                            ids=np.insert(q.ids,k+1,q.ids[k])
                            ts=np.r_[q.ticks[:k+1],q.ticks[k]+delay,q.ticks[k+1:]+delay]
                            new=Route(ids.astype(np.int32),ts.astype(np.int32),expand(graph[0],ids,ts,stride,cfg))
                            add(a,new)
                        if time.perf_counter()>deadline-.055:break
            if time.perf_counter()>deadline-.025:break
            local,rec=options.select(min(.12,max(.001,deadline-time.perf_counter()-.015)),{},seed)
            rec.update(missing=i,group=sorted(group));log.append(rec)
            if len(local)==len(group):
                chosen={**fixed,**{a:options.routes[k] for a,k in local.items()}}
                if len(chosen)==n:return chosen
                break
    return chosen
