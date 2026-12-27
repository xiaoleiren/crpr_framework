"""Candidate gate schedules with room-induced static travel lower bounds.
Separation/padding are search restrictions, not necessity certificates.
"""
from pathlib import Path
import sys,itertools,time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v52'))
from gate_schedule import prepare,select_schedule
from fragments import Task,piece

def model(d,graph,cfg,stride,cap):
    prep=prepare(d,graph,cfg,stride,cap)
    if prep is None:return None
    gates,models,ev,_=prep;xy,off,nb,du=graph
    mid=[(l+h)/2 for q,l,h,yl,yh in gates]
    region=np.searchsorted(mid,xy[:,0])
    src=np.repeat(np.arange(len(xy)),np.diff(off));same=region[src]==region[nb]
    masks=[np.ascontiguousarray(same&(region[src]==k),np.uint8) for k in range(len(mid)+1)]
    D=dijkstra(csr_matrix((du[same],(src[same],nb[same])),shape=(len(xy),len(xy))),directed=True)
    return gates,models,ev,D,region,masks,prep

def schedule(m,n,cap,firsts,gap=2,pad=0,policy=0,jitter=None,switch=0):
    gates,models,ev,D,region,masks,prep=m
    positions=np.zeros(n,int);last=[None]*n;assigned=[[] for _ in gates];slots=[[] for _ in range(n)]
    pending={(k,s):sum((k,s) in e for e in ev) for k in range(len(gates)) for s in (1,-1)}
    total=sum(pending.values())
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
                a=D[i,u]+pad if prev is None else prev[2]+prev[3]+D[prev[1],u]+pad
                b=cap-du-D[v,i+n] if p+1==len(seq) else cap-du-min(D[v,oo[0]]+oo[2]+D[oo[1],i+n] for kk,oo in models[seq[p+1][0]][0].items() if kk[0]==seq[p+1][1])
                if not np.isfinite(a) or not np.isfinite(b):continue
                h=assigned[k];t=max(int(a),h[-1][0]+gap if h else 0)
                if h and h[-1][1][0]!=sign and switch:t=max(t,h[-1][0]+opts[h[-1][1]][2]+switch)
                while any(t-start<=max_d and not safe[old,key][t-start] for start,old in reversed(h) if t-start<=max_d):t+=1
                # Slack-aware choice among currently available requests.
                rank=(max(0,t-b),t+(.08 if policy else .01)*b+(jitter[i] if jitter is not None else 0),b,i,tr)
                if best is None or rank<best[0]:best=(rank,i,k,key,t,u,v,du,e,int(b))
        if best is None:break
        _,i,k,key,t,u,v,du,e,b=best
        positions[i]+=1;pending[k,key[0]]-=1;assigned[k].append((t,key));last[i]=(u,v,t,du)
        slots[i].append(dict(gate=k,direction=key[0],track=key[1],tick=t,duration=du,edge=e,entry=u,exit=v,latest=b))
    return dict(firsts=list(firsts),gap=gap,pad=pad,switch=switch,policy=policy,slots=slots,
         missing_events=total-sum(map(len,slots)),late_ticks=sum(max(0,z['tick']-z['latest']) for row in slots for z in row),
         last_event_tick=max((z['tick']+z['duration'] for row in slots for z in row),default=0))

def candidates(m,n,cap,gap,pad,deadline,switch=0):
    c=[]
    for first in itertools.product((1,-1),repeat=len(m[0])):
        if time.perf_counter()>=deadline:break
        s=schedule(m,n,cap,first,gap,pad,switch=switch)
        c.append(s)
    return sorted(c,key=lambda r:(r['missing_events'],r['late_ticks'],r['last_event_tick']))

def decompose(s,m,graph,n,cap,stride,cfg):
    """Every agent's non-transit fragments partition the complement of its
    fixed gate intervals. Endpoint anchors exist at time zero and horizon."""
    gates,models,ev,D,region,masks,prep=m
    if s['missing_events'] or s['late_ticks']:return None
    tasks=[];transits={};anchors={}
    for i,row in enumerate(s['slots']):
        if [(z['gate'],z['direction']) for z in row]!=ev[i]:return None
        at=0;node=i
        anchors[('a',i,0)]=piece(i,graph[0],[i],[0],stride,cfg)
        anchors[('a',i,1)]=piece(i,graph[0],[n+i],[cap],stride,cfg)
        for k,z in enumerate(row):
            u,v,t,du=z['entry'],z['exit'],z['tick'],z['duration']
            if region[node]!=region[u] or not np.isfinite(D[node,u]) or t-at<D[node,u]:return None
            tasks.append(Task(('f',i,k),i,node,u,at,t,int(region[node]),'approach' if k==0 else 'transfer'))
            transits[('g',i,k)]=piece(i,graph[0],[u,v],[t,t+du],stride,cfg)
            at=t+du;node=v
        if region[node]!=region[i+n] or not np.isfinite(D[node,i+n]) or cap-at<D[node,i+n]:return None
        tasks.append(Task(('f',i,len(row)),i,node,n+i,at,cap,int(region[node]),'exit' if row else 'local'))
    return tasks,transits,anchors
