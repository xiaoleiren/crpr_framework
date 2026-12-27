"""V52: route-aware directed gate-slot scheduling.
This is a restricted event relaxation: mandatory midpoint crossings only,
fixed local primitives, static shortest travel between events, no waiting
capacity or intermediate collisions. Feasibility here is not MAPF feasibility.
"""
from pathlib import Path
import sys,itertools,time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from gate_throughput import local_tracks,transit_pair_ok
from light_support import environment_from_instance,expand
from resources import corridors,crossing_data

def prepare(d,graph,cfg,stride,cap):
    env=environment_from_instance(d);gates=corridors(env,cfg.r_agent)
    xy,off,nb,du=graph;src=np.repeat(np.arange(len(xy)),np.diff(off))
    n=len(d['starts']);models=[];events=[[] for _ in range(n)]
    if not gates or any(q!=0 for q,*_ in gates):return None
    dist=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),directed=True)
    for k,(q,l,h,yl,yh) in enumerate(gates):
        tracks=local_tracks(env,q,l,h,yl,yh,cfg,stride,stride*cfg.dt)
        if tracks is None:return None
        opts={}
        for a,duration,p in tracks[1:]:
            ids=[int(np.argmin(np.linalg.norm(xy-y,axis=1))) for y in a]
            if not np.allclose(xy[ids],a,rtol=0,atol=1e-8):return None
            for sign in (1,-1):
                u,v=ids if sign==1 else ids[::-1]
                e=np.flatnonzero((src==u)&(nb==v))
                if len(e)!=1:return None
                e=int(e[0])
                opts[(sign, len(opts)//2)]=(u,v,int(du[e]),e,expand(xy,[u,v],[0,int(du[e])],stride,cfg))
        # Certified active-segment overlap lookup by directed track and lag.
        max_d=max(o[2] for o in opts.values())
        safe={(a,b):np.array([transit_pair_ok(oa[4],ob[4],t,stride,cfg) for t in range(max_d+1)],bool)
              for a,oa in opts.items() for b,ob in opts.items()}
        models.append((opts,safe,max_d))
        m=(l+h)/2
        for i,(s,g) in enumerate(zip(d['starts'],d['goals'])):
            if (s[q]<m)!=(g[q]<m):events[i].append((k,1 if s[q]<m else -1))
    for i,e in enumerate(events):
        if e and e[0][1]<0:e.reverse()
    return gates,models,events,dist

def run_schedule(prep,n,cap,firsts,policy):
    gates,models,ev,dist=prep;positions=np.zeros(n,int);last=[None]*n
    assigned=[[] for _ in gates];slots=[[] for _ in range(n)]
    pending={(k,s):sum((k,s) in e for e in ev) for k in range(len(gates)) for s in (1,-1)}
    total=sum(pending.values())
    # Respect event order at each gate. Two batch phases are a deliberate
    # restriction; test every orientation combination, not proof of necessity.
    for _ in range(total):
        best=None
        for i,seq in enumerate(ev):
            p=positions[i]
            if p==len(seq):continue
            k,sign=seq[p];opts,safe,max_d=models[k]
            if sign!=firsts[k] and pending[k,firsts[k]]:continue
            prev=last[i]
            for tr in (0,1):
                key=(sign,tr);u,v,du,e,_=opts[key]
                a=dist[i,u] if prev is None else prev[2]+prev[3]+dist[prev[1],u]
                b=cap-du-dist[v,i+n]
                # Include shortest connection and final goal after a possible
                # second gate; this is a static optimistic deadline.
                if p+1<len(seq):
                    k2,s2=seq[p+1]
                    b=cap-du-min(dist[v,oo[0]]+oo[2]+dist[oo[1],i+n] for kk,oo in models[k2][0].items() if kk[0]==s2)
                if not np.isfinite(a) or not np.isfinite(b):continue
                h=assigned[k];t=max(int(a),h[-1][0] if h else 0)
                while any(t-start<=max_d and not safe[old,key][t-start] for start,old in reversed(h) if t-start<=max_d):t+=1
                # Earlier departures + min-slack ordering; avoid postponing
                # critical through traffic. Never assume a queue is realizable.
                rank=(max(0,t-b),t+(0.08 if policy else .01)*b, b, i,tr)
                if best is None or rank<best[0]:best=(rank,i,k,key,t,u,v,du,e,int(b))
        if best is None:break
        _,i,k,key,t,u,v,du,e,b=best
        assigned[k].append((t,key));positions[i]+=1;pending[k,key[0]]-=1
        last[i]=(u,v,t,du)
        slots[i].append(dict(gate=k,direction=key[0],track=key[1],tick=t,edge=e,duration=du,entry=u,exit=v,latest=b))
    complete=sum(len(z)==len(v) for z,v in zip(slots,ev))
    late=sum(max(0,z['tick']-z['latest']) for row in slots for z in row)
    missing=total-sum(len(z) for z in slots)
    return dict(firsts=list(firsts),policy=policy,slots=slots,missing_events=missing,late_ticks=late,complete_agents=complete,
                last_event_tick=max((z['tick']+z['duration'] for row in slots for z in row),default=0))

def select_schedule(prep,n,cap,deadline):
    best=None;trials=[]
    for signs in itertools.product((1,-1),repeat=len(prep[0])):
        for policy in (0,1):
            if time.perf_counter()>deadline:break
            r=run_schedule(prep,n,cap,signs,policy)
            k=(r['missing_events'],r['late_ticks'],r['last_event_tick'])
            trials.append({x:y for x,y in r.items() if x!='slots'})
            if best is None or k<best[0]:best=(k,r)
    return (best[1] if best else None),trials

def edge_windows(graph,gates,cfg,cap,slots,strict=False,slack=4,crossings=None):
    lo=np.zeros(len(graph[2]),np.int32);hi=np.full(len(graph[2]),cap,np.int32)
    if crossings is None:crossings=crossing_data(graph,gates,cfg)
    for z in slots:
        ix,di,offset=crossings[z['gate']];hit=ix==z['edge']
        if not hit.any():raise ValueError('track does not cross gate')
        target=z['tick']+float(offset[hit][0])
        keep=di==z['direction']
        if strict:keep=hit
        hi[ix[~keep]]=-1
        lo[ix[keep]]=np.maximum(lo[ix[keep]],np.ceil(target-slack-offset[keep]-1e-9).astype(np.int32))
        hi[ix[keep]]=np.minimum(hi[ix[keep]],np.floor(target+slack-offset[keep]+1e-9).astype(np.int32))
    return lo,hi

def terminal_admission(prep,schedule,d,cfg,stride,cap):
    """Evidence from the selected active events, conditional on them being
    realized. Not necessary constraints on unrestricted MAPF solutions."""
    n=len(d['starts']);first=np.full(n,cap,np.int32);last=np.zeros(n,np.int32)
    diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    for i,row in enumerate(schedule['slots']):
        for z in row:
            p=prep[1][z['gate']][0][(z['direction'],z['track'])][4]
            a=p[:-1];v=p[1:]-a;vv=np.sum(v*v,axis=1)
            for side,points in enumerate((d['starts'],d['goals'])):
                w=points[:,None,:]-a[None,:,:]
                t=np.clip(np.divide(np.sum(w*v,axis=2),vv[None,:],out=np.zeros(w.shape[:2]),where=vv[None,:]>0),0,1)
                coll=np.sum((w-t[:,:,None]*v[None,:,:])**2,axis=2)<=diam**2
                coll[i]=False
                for j in np.flatnonzero(coll.any(1)):
                    k=np.flatnonzero(coll[j])
                    if side==0:first[j]=min(first[j],z['tick']+int(k[0]//stride))
                    else:last[j]=max(last[j],z['tick']+int(k[-1]//stride)+1)
    return first,last
