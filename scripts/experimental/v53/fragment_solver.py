"""Region event-fragment repair. Research only, original physical horizon.
Fixed gate reservations, finite active fragments, transactionally repaired.
Entire agent routes are accepted only after stitching and original audit.
"""
import argparse,sys,time,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import validate_save
from region_schedule import model,candidates,decompose,schedule
from fragments import plan,fast_clash as clash,assemble
from reassign import improve

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,
          mode='fragment',gap=3,pad=5,switch=8,orientation=None,variant=0,schedule_selector=None,joint_repair=None):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d,cfg,g,cap,stride,_,base,score=initialize(file,'staggered');n=len(base)
    cutoff=deadline-(1.05 if n>=80 else .68);rng=np.random.default_rng(seed)
    m=model(d,g,cfg,stride,cap)
    r=dict(instance=Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,strict_success=False,status='failed',cap_ticks=cap,hard_log=[],events=[])
    if m is None:return r
    if schedule_selector is not None:
        cc=schedule_selector(m,n,cap,gap,pad,min(cutoff-.2,t0+1.0),switch)
    elif orientation is None:
        # Use both outward/inward orders if needed; same physical model.
        cc=candidates(m,n,cap,gap,pad,min(cutoff-.2,t0+1.0),switch)
    else:cc=[schedule(m,n,cap,orientation,gap,pad,switch=switch)]
    selected=None
    for s in cc:
        dec=decompose(s,m,g,n,cap,stride,cfg)
        if dec is not None:selected=(s,dec);break
    if selected is None:
        r.update(status='no_schedule',max_agents_planned=0,elapsed_s=time.perf_counter()-t0);return r
    s,(tasks,transits,anchors)=selected
    precomputed={}
    if mode=='matched':
        z=improve(s,m,g,n,cap,stride,cfg,min(cutoff-.15,time.perf_counter()+max(.08,(cutoff-time.perf_counter())*.28)),max_swaps=25)
        if z is not None:
            s,(tasks,transits,anchors),precomputed,failed,unknown,report=z
            r['ownership_repair']=report
    r['schedule']=s
    static={**transits,**anchors};T={t.key:t for t in tasks};D=m[3]
    # A start/goal anchor is only a point reservation, never a fake completed
    # agent. All fixed pieces must be mutually compatible (including endpoints).
    ss=list(static.values())
    for i,p in enumerate(ss):
        for q in ss[i+1:]:
            if clash(p,q,stride,cfg):
                r.update(status='fixed_event_conflict',max_agents_planned=0,elapsed_s=time.perf_counter()-t0);return r
    slack={t.key:t.end-t.begin-D[t.start,t.goal] for t in tasks}
    if variant==1:
        order=sorted(T,key=lambda k:(T[k].kind=='local',slack[k],-score[T[k].owner],T[k].begin,k))
    elif variant==2:
        order=sorted(T,key=lambda k:(T[k].kind not in ('exit','transfer'),T[k].begin,slack[k],k))
    else:
        order=sorted(T,key=lambda k:(slack[k],T[k].kind=='local',-score[T[k].owner],T[k].begin,k))
    routes={};best={};witness=dict(precomputed);intrinsic=set();difficulty={k:1. for k in T};attempt={k:0 for k in T};seen=set()
    log=r['hard_log'];ev=r['events'];r['preparation_s']=time.perf_counter()-t0
    def complete(p):
        missing={T[k].owner for k in T if k not in p}
        return n-len(missing)
    def remember():
        nonlocal best
        if (len(routes),complete(routes))>(len(best),complete(best)):
            best=routes.copy()
            if progress:Path(progress).write_text(json.dumps(dict(max_agents_planned=complete(best),fragments=len(best),total_fragments=len(tasks),calls=len(log))))
    def hard(k,fixed,until,limit=.10,back=None):
        t=T[k]
        if back is None:back=(t.kind in ('approach','transfer'))
        now=time.perf_counter()
        q,rc,st,v=plan(g,t,m[5][t.region],{**static,**fixed},cfg,stride,min(until,now+limit),back)
        log.append(dict(key=k,kind=t.kind,rc=rc,reason=int(st[4]),expanded=int(st[0]),tests=int(st[1]),fixed=len(fixed),reverse=bool(back),elapsed_s=time.perf_counter()-now))
        return q,rc,v
    cover=time.perf_counter()+.60*max(0,cutoff-time.perf_counter())
    for j,k in enumerate(order):
        if time.perf_counter()>=cover-.005:break
        lim=min(.14,max(.004,(cover-time.perf_counter())/(len(order)-j)))
        if k in precomputed and not any(clash(precomputed[k],p,stride,cfg) for p in routes.values()):q,rc,v=precomputed[k],1,{}
        else:q,rc,v=hard(k,routes,cover,lim)
        if q is not None:routes[k]=q
        else:difficulty[k]+=1
    r.update(initial_attempted=j+1 if order else 0,initial_fragments=len(routes),initial_planned=complete(routes))
    remember()
    if mode!='norepair':
        # Repair only finite pieces; keep every unaffected trajectory portion.
        while len(best)<len(T) and time.perf_counter()<cutoff-.025:
            missing=[k for k in order if k not in routes and k not in intrinsic]
            if not missing:break
            k=min(missing,key=lambda z:(attempt[z],-difficulty[z],slack[z],z));attempt[k]+=1
            q,rc,v=hard(k,routes,cutoff-.01,.075,back=(attempt[k]%2==0)^ (T[k].kind in ('approach','transfer')))
            if q is not None:routes[k]=q;remember();continue
            difficulty[k]=min(30.,difficulty[k]+1)
            keys=list(routes)
            if not keys:continue
            cand=None;rem=[];method='vote'
            # Conditional solo witness: static reserved gate events remain.
            # Search exhaustion is only for this fixed finite schedule.
            if k not in witness:
                z,zrc,_=hard(k,{},cutoff-.01,.10,back=T[k].kind in ('approach','transfer'))
                if z is not None:witness[k]=z
                elif zrc==-1:
                    zz,zrc2,_=hard(k,{},cutoff-.01,.10,back=T[k].kind not in ('approach','transfer'))
                    if zz is not None:witness[k]=zz
                    elif zrc2==-1:intrinsic.add(k);continue
            if k in witness:
                blockers=[a for a,p in routes.items() if clash(witness[k],p,stride,cfg)]
                if len(blockers)<=max(2,3+attempt[k]%5):
                    cand=witness[k];rem=blockers;method='solo_witness'
            ranked=sorted(keys,key=lambda a:(-v.get(a,0),T[a].region!=T[k].region,-max(0,min(T[a].end,T[k].end)-max(T[a].begin,T[k].begin)),a))
            size=min(len(keys),2+attempt[k]%7)
            if cand is None:
                # Use votes to propose release sets, then exact witness
                # verification. No global infeasibility claim.
                for group in (ranked[:1],ranked[:size],ranked[:min(len(keys),size*2)]):
                    if time.perf_counter()>cutoff-.025:break
                    z,zrc,_=hard(k,{a:p for a,p in routes.items() if a not in group},cutoff-.01,.04)
                    if z is not None:
                        actual=[a for a,p in routes.items() if clash(z,p,stride,cfg)]
                        if len(actual)<=size*2:cand=z;rem=actual;method='release';break
            if cand is None:
                top=ranked[:min(len(keys),2*size)]
                rem=ranked[:size]
            trial={a:p for a,p in routes.items() if a not in rem}
            if joint_repair is not None and 1<=len(rem)<=7 and time.perf_counter()<cutoff-.035:
                group=[k]+rem
                jr,info=joint_repair(g,[T[a] for a in group],m[5],{**static,**trial},cfg,stride,
                    min(cutoff-.022,time.perf_counter()+.18),initial={**{a:routes[a] for a in rem},**({k:cand} if cand is not None else {})})
                ev.append(dict(key=k,method='bounded_joint',group=group,info=info,accepted=jr is not None))
                if jr is not None:
                    routes={**trial,**jr};remember();continue
            todo=[k]+sorted(rem,key=lambda a:(-difficulty[a],slack[a],a))
            if cand is not None:trial[k]=cand;todo=todo[1:]
            for a in todo:
                if time.perf_counter()>cutoff-.01:break
                z,_,_=hard(a,trial,cutoff-.01,.065,back=(attempt[k]%3==0)^(T[a].kind in ('approach','transfer')))
                if z is not None:trial[a]=z
            fingerprint=tuple((a,trial[a].ids.tobytes(),trial[a].ticks.tobytes()) for a in sorted(trial))
            delta=sum(difficulty[a] for a in trial if a not in routes)-sum(difficulty[a] for a in routes if a not in trial)
            accept=len(trial)>len(routes) or (len(trial)==len(routes) and k in trial and delta>=-1e-9 and fingerprint not in seen)
            ev.append(dict(key=k,method=method,removed=rem,before=len(routes),after=len(trial),accepted=bool(accept)))
            if accept:routes=trial;seen.add(fingerprint);remember()
    r.update(total_fragments=len(T),best_fragments=len(best),max_agents_planned=complete(best),intrinsic_failures=list(intrinsic),hard_calls=len(log))
    if len(best)==len(T):
        # All seams are absolute, rest-to-rest and fully covered.
        final=assemble(n,tasks,transits,best,g,cfg,stride,cap)
        r['solution_ticks']=max(int(p.ticks[-1]) for p in final.values())
        if len(final)==n and r['solution_ticks']<=cap:validate_save(final,g,d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t0
    return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['fragment','norepair','matched'],default='fragment');a.add_argument('--gap',type=int,default=3);a.add_argument('--pad',type=int,default=5);a.add_argument('--switch',type=int,default=8);a.add_argument('--variant',type=int,default=0);a.add_argument('--orientation',nargs=2,type=int);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode,x.gap,x.pad,x.switch,x.orientation,x.variant)),flush=True)
