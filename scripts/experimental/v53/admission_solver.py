"""Dynamic gate-slot admission: reserve event chains only when complete room
fragments and gate transits can be joined into a route. Unassigned slots are
not hard reservations. Same-route fallback is opt-in, same final certificate.
"""
from pathlib import Path
import argparse,sys,time,itertools,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import native_plan,reverse_graph,ReverseReservationCache,Pool,Route,expand,validate_save
from region_schedule import model,candidates
from fragments import Task,Piece,piece,plan,fast_clash,assemble

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,mode='admission'):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d,cfg,g,cap,stride,cut,order,score=initialize(file,'staggered');n=len(order)
    cutoff=deadline-(1.05 if n>=80 else .68);rng=np.random.default_rng(seed)
    rgraph,perm=reverse_graph(g,n);rev=ReverseReservationCache(g,rgraph,perm,cap,stride,cfg);pair=Pool(n,cfg,stride)
    m=model(d,g,cfg,stride,cap) if mode!='control' else None
    schedule=None;chains={};anchors={};gateslots={}
    if m is not None:
        cc=candidates(m,n,cap,3,5,min(cutoff-.2,t0+.85),8)
        schedule=next((s for s in cc if s['missing_events']==0 and s['late_ticks']==0),None)
    if schedule:
        D=m[3]
        for i,row in enumerate(schedule['slots']):
            for z in row:gateslots.setdefault((z['gate'],z['direction']),[]).append(z)
            anchors[('a',i,0)]=piece(i,g[0],[i],[0],stride,cfg)
            anchors[('a',i,1)]=piece(i,g[0],[n+i],[cap],stride,cfg)
        for i,req in enumerate(m[2]):
            if not req:continue
            opts=[]
            for chain in itertools.product(*(gateslots[q] for q in req)):
                prev=i;at=0;good=True
                for z in chain:
                    if not np.isfinite(D[prev,z['entry']]) or z['tick']-at<D[prev,z['entry']]:good=False;break
                    prev=z['exit'];at=z['tick']+z['duration']
                if not good or not np.isfinite(D[prev,i+n]) or cap-at<D[prev,i+n]:continue
                delta=sum(abs(z['tick']-orig['tick']) for z,orig in zip(chain,schedule['slots'][i]))
                # Near nominal first, then alternative slot assignments.
                opts.append((delta,chain))
            opts.sort(key=lambda z:(z[0],tuple(q['tick'] for q in z[1]),tuple(q['track'] for q in z[1])))
            chains[i]=[q for _,q in opts]
    r=dict(instance=Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode=mode,strict_success=False,status='failed',cap_ticks=cap,events=[],hard_log=[],preparation_s=time.perf_counter()-t0,gate_candidate_agents=len(chains),gate_candidate_chains=sum(map(len,chains.values())))
    routes={};best={};cache={};attempt=np.zeros(n,int);difficulty=np.ones(n);seen=set();calls=0;gate_calls=0;gate_success=0
    log=r['hard_log']
    def full_piece(i,p):
        key=id(p)
        if key in cache:return cache[key][1]
        ids=p.ids;ticks=p.ticks;sample=p.samples
        if ticks[-1]<cap:
            ids=np.r_[ids,ids[-1]].astype(np.int32);ticks=np.r_[ticks,cap].astype(np.int32);sample=np.concatenate([sample,np.repeat(sample[-1:],(cap-int(p.ticks[-1]))*stride,axis=0)])
        z=Piece(i,ids,ticks,sample)
        if len(cache)>400:cache.clear()
        cache[key]=(p,z)
        return z
    def try_chain(i,chain,book,until):
        T=[];trans={};at=0;u=i;votes={}
        for k,z in enumerate(chain):
            p=piece(i,g[0],[z['entry'],z['exit']],[z['tick'],z['tick']+z['duration']],stride,cfg)
            bad=[a for a,q in book.items() if fast_clash(p,q,stride,cfg)]
            if bad:
                for a in bad:
                    if isinstance(a,int):votes[a]=votes.get(a,0)+10
                return None,votes
            trans[('g',i,k)]=p
            T.append(Task(('f',i,k),i,u,z['entry'],at,z['tick'],int(m[4][u]),'approach' if k==0 else 'transfer'))
            u=z['exit'];at=z['tick']+z['duration']
        T.append(Task(('f',i,len(chain)),i,u,i+n,at,cap,int(m[4][u]),'exit'))
        got={}
        # Most constrained connection first, then other region pieces.
        T.sort(key=lambda t:t.end-t.begin-m[3][t.start,t.goal])
        for t in T:
            p,rc,st,v=plan(g,t,m[5][t.region],book,cfg,stride,until,back=t.kind in ('approach','transfer'))
            for a,k in v.items():
                if isinstance(a,int):votes[a]=votes.get(a,0)+k
            if p is None:return None,votes
            got[t.key]=p
        # assemble uses original endpoint convention; only agent i here.
        seq=sorted(list(trans.values())+list(got.values()),key=lambda p:(p.begin,p.end))
        ids=[];tt=[]
        for p in seq:
            if ids:
                if ids[-1]!=p.ids[0] or tt[-1]!=p.ticks[0]:raise ValueError('seam')
                ids.extend(p.ids[1:]);tt.extend(p.ticks[1:])
            else:ids.extend(p.ids);tt.extend(p.ticks)
        while len(ids)>2 and ids[-1]==ids[-2]:ids.pop();tt.pop()
        ids=np.array(ids,np.int32);tt=np.array(tt,np.int32)
        return Route(ids,tt,expand(g[0],ids,tt,stride,cfg)),votes
    def hard(i,fixed,until,limit=.10,back=None):
        nonlocal calls,gate_calls,gate_success
        now=time.perf_counter();lim=min(until,now+limit);votes={}
        if back is None:back=calls%4==3
        if i in chains and chains[i] and mode!='control':
            book={**anchors,**{j:full_piece(j,p) for j,p in fixed.items()}}
            tlim=lim if mode=='admission_only' else min(lim,now+max(.003,(lim-now)*.55))
            # Try nearby and dissimilar event chains. No unassigned transit
            # is made a hard reservation; exact full routes decide admission.
            opts=chains[i];shift=(attempt[i]*3)%len(opts)
            seq=opts[:4]+opts[shift:shift+5] if shift else opts[:9]
            for chain in seq:
                if time.perf_counter()>=tlim-.001:break
                gate_calls+=1;p,v=try_chain(i,chain,book,tlim)
                for j,k in v.items():votes[j]=votes.get(j,0)+k
                if p is not None:
                    # Independently recheck entire proposed path against all
                    # committed complete routes; no phantom missing fragment.
                    if any(pair.conflict(p,q) for q in fixed.values()):raise RuntimeError('admission collision')
                    gate_success+=1;calls+=1;log.append(dict(agent=int(i),method='admission',rc=1,fixed=len(fixed),elapsed_s=time.perf_counter()-now))
                    return p,1,votes
            if mode=='admission_only':
                calls+=1;log.append(dict(agent=int(i),method='admission_only',rc=-1,fixed=len(fixed),elapsed_s=time.perf_counter()-now));return None,-1,votes
        if back:p,st,rc,v=rev.plan(i,n,fixed,lim)
        else:p,st,rc,v=native_plan(g,i,n,cap,stride,fixed,cfg,lim,sipp=True)
        for j,k in zip(fixed,v):
            if k:votes[j]=votes.get(j,0)+int(k)
        calls+=1;log.append(dict(agent=int(i),method='fallback',reverse=bool(back),rc=int(rc),fixed=len(fixed),elapsed_s=time.perf_counter()-now))
        return p,int(rc),votes
    def remember():
        nonlocal best
        if len(routes)>len(best):
            best=routes.copy()
            if progress:Path(progress).write_text(json.dumps(dict(max_agents_planned=len(best),gate_calls=gate_calls,gate_success=gate_success,calls=calls)))
    cover=time.perf_counter()+.65*max(0,cutoff-time.perf_counter())
    for k,i in enumerate(order):
        if time.perf_counter()>cover-.008:break
        p,rc,v=hard(i,routes,cover,min(.14,max(.004,(cover-time.perf_counter())/(n-k))))
        if p is not None:routes[i]=p
        else:difficulty[i]+=1
    r.update(initial_attempted=k+1,initial_planned=len(routes));remember()
    while len(best)<n and time.perf_counter()<cutoff-.025:
        i=min((a for a in order if a not in routes),key=lambda a:(attempt[a],-difficulty[a],-score[a],a));attempt[i]+=1
        p,rc,v=hard(i,routes,cutoff-.01,.080)
        if p is not None:routes[i]=p;remember();continue
        difficulty[i]=min(20,difficulty[i]+1);keys=list(routes)
        if not keys:continue
        rank=sorted(keys,key=lambda a:(-int(cut[n+a,i]),-v.get(a,0),a));k=min(len(keys),2+(attempt[i]-1)%6)
        rem=rank[:k];witness=None;method='vote'
        for group in (rank[:1],rank[:k],rank[:max(k,len(keys)//2)]):
            if time.perf_counter()>cutoff-.025:break
            q,rr,_=hard(i,{a:p for a,p in routes.items() if a not in group},cutoff-.01,.045)
            if q is not None:
                bs=[a for a,p in routes.items() if pair.conflict(p,q)]
                if len(bs)<=max(3,k):rem=bs;witness=q;method='release';break
        trial={a:p for a,p in routes.items() if a not in rem};seq=[i]+sorted(rem,key=lambda a:(-difficulty[a],-score[a],a))
        if witness is not None:trial[i]=witness;seq=seq[1:]
        for a in seq:
            if time.perf_counter()>cutoff-.01:break
            q,_,_=hard(a,trial,cutoff-.01,.075)
            if q is not None:trial[a]=q
        sig=tuple((a,trial[a].ids.tobytes(),trial[a].ticks.tobytes()) for a in sorted(trial))
        delta=sum(difficulty[a] for a in trial if a not in routes)-sum(difficulty[a] for a in routes if a not in trial)
        yes=len(trial)>len(routes) or (len(trial)==len(routes) and i in trial and delta>=0 and sig not in seen)
        r['events'].append(dict(agent=int(i),method=method,removed=[int(a) for a in rem],before=len(routes),after=len(trial),accepted=bool(yes)))
        if yes:routes=trial;seen.add(sig);remember()
    r.update(max_agents_planned=len(best),hard_calls=calls,gate_calls=gate_calls,gate_success=gate_success)
    if len(best)==n:
        r['solution_ticks']=max(int(p.ticks[-1]) for p in best.values())
        if r['solution_ticks']<=cap:validate_save(best,g,d,cfg,stride,deadline,output,r)
    r['elapsed_s']=time.perf_counter()-t0
    return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--mode',choices=['admission','control','admission_only'],default='admission');x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.mode)),flush=True)
