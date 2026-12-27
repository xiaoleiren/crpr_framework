"""V54 event occupancy relaxation. Counts active room pieces, not physical
packing capacity. Gate transits are excluded from this half-open count.
All returned schedules still require V53 decomposition and strict planning."""
from pathlib import Path
import sys, itertools, time, copy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'))
from region_schedule import schedule, decompose

def occupancy(s,m,n,cap):
    reg=m[4]; nr=len(m[0])+1
    diff=np.zeros((nr,cap+1),int)
    for i,row in enumerate(s['slots']):
        start=0; r=reg[i]
        for z in row:
            a,b=z['tick'],z['tick']+z['duration']
            if not 0<=start<=a<=b<=cap: return None
            diff[r,start]+=1;diff[r,a]-=1
            start=b;r=reg[z['exit']]
        diff[r,start]+=1;diff[r,cap]-=1
    return np.cumsum(diff,axis=1)[:,:cap]

def target(m,n):
    nr=len(m[0])+1
    return np.maximum(np.bincount(m[4][:n],minlength=nr),np.bincount(m[4][n:2*n],minlength=nr))

def pressure(s,m,n,cap):
    occ=occupancy(s,m,n,cap)
    if occ is None:return (10**9,)*3
    extra=np.maximum(0,occ-target(m,n)[:,None])
    return int(extra.max()),int(np.sum(extra**2)),int(occ.max())

def batched(m,n,cap,firsts,gap=3,pad=5,switch=8,batch=8,aware=True):
    # Flexible batch size is an upper quota only when opposite demand is
    # ready. An unavailable direction does not force a deadlock.
    gates,models,ev,D,reg,_,_=m
    pos=np.zeros(n,int);last=[None]*n;assigned=[[] for _ in gates];slots=[[] for _ in range(n)]
    pending={(k,s):sum((k,s) in seq for seq in ev) for k in range(len(gates)) for s in (1,-1)}
    total=sum(pending.values()); phase=list(firsts);counts=[0]*len(gates)
    room=np.bincount(reg[:n],minlength=len(gates)+1).copy()
    goals=target(m,n)
    for _ in range(total):
        ready={(k,s):[] for k in range(len(gates)) for s in (1,-1)}
        for i,seq in enumerate(ev):
            p=pos[i]
            if p<len(seq):ready[seq[p]].append(i)
        best=None
        for k in range(len(gates)):
            s=phase[k]
            if pending[k,-s] and ready[k,-s] and (counts[k]>=batch or not pending[k,s] or not ready[k,s]):s=-s
            if not ready[k,s]:continue
            opts,safe,max_d=models[k]
            for i in ready[k,s]:
                p=pos[i];seq=ev[i];prev=last[i]
                for tr in (0,1):
                    key=(s,tr);u,v,du,e,_=opts[key]
                    a=D[i,u]+pad if prev is None else prev[2]+prev[3]+D[prev[1],u]+pad
                    b=cap-du-D[v,i+n] if p+1==len(seq) else cap-du-min(D[v,oo[0]]+oo[2]+D[oo[1],i+n] for kk,oo in models[seq[p+1][0]][0].items() if kk[0]==seq[p+1][1])
                    if not np.isfinite(a) or not np.isfinite(b):continue
                    h=assigned[k];t=max(int(a),h[-1][0]+gap if h else 0)
                    if h and h[-1][1][0]!=s:t=max(t,h[-1][0]+opts[h[-1][1]][2]+switch)
                    while any(t-st<=max_d and not safe[old,key][t-st] for st,old in reversed(h) if t-st<=max_d):t+=1
                    # Pending-agent room count is a prioritization signal only,
                    # not the exact occupancy constraint (computed afterward).
                    delta=max(0,room[reg[v]]+1-goals[reg[v]])-max(0,room[reg[u]]-goals[reg[u]])
                    rank=(max(0,t-b),t+.01*b+(2*delta if aware else 0),b,i,tr)
                    if best is None or rank<best[0]:best=(rank,i,k,key,t,u,v,du,e,int(b))
        if best is None:break
        _,i,k,key,t,u,v,du,e,b=best
        if phase[k]!=key[0]:phase[k]=key[0];counts[k]=0
        counts[k]+=1;room[reg[u]]-=1;room[reg[v]]+=1
        pos[i]+=1;pending[k,key[0]]-=1;assigned[k].append((t,key));last[i]=(u,v,t,du)
        slots[i].append(dict(gate=k,direction=key[0],track=key[1],tick=t,duration=du,edge=e,entry=u,exit=v,latest=b))
    return dict(firsts=list(firsts),gap=gap,pad=pad,switch=switch,policy='batched',batch=batch,aware=aware,slots=slots,
         missing_events=total-sum(map(len,slots)),late_ticks=sum(max(0,z['tick']-z['latest']) for row in slots for z in row),
         last_event_tick=max((z['tick']+z['duration'] for row in slots for z in row),default=0))

def retime(s,m,n,cap,seconds=2.,capacity=True,flexible=False,nogoods=(),near=False,peak_limit=None):
    """CP-SAT: preserve event order at each gate and track/owner; adjust all
    timestamps jointly. Hard cumulative constraints on room-fragment intervals.
    The optimum/bound are only for this particular conservative order model."""
    from ortools.sat.python import cp_model
    md=cp_model.CpModel();D=m[3];reg=m[4];nr=len(m[0])+1;K=target(m,n)
    T={};I=[[] for _ in range(nr)];gates=[[] for _ in m[0]];deviations=[]
    for i,row in enumerate(s['slots']):
        st=0;node=i
        for j,z in enumerate(row):
            k=(i,j);t=md.new_int_var(0,cap-z['duration'],f't{i}_{j}');T[k]=t
            md.add(t>=st+int(D[node,z['entry']])+s['pad'])
            length=md.new_int_var(0,cap,f'L{i}_{j}');md.add(length==t-st)
            I[reg[node]].append(md.new_interval_var(st,length,t,f'R{i}_{j}'))
            st=t+z['duration'];node=z['exit'];gates[z['gate']].append((z['tick'],k,z))
            md.add_hint(t,min(cap-z['duration'],max(0,z['tick'])))
            if near:
                dv=md.new_int_var(0,cap,f'dev{i}_{j}');md.add_abs_equality(dv,t-z['tick']);deviations.append(dv)
        md.add(st+int(D[node,i+n])<=cap)
        length=md.new_int_var(0,cap,f'F{i}');md.add(length==cap-st)
        I[reg[node]].append(md.new_interval_var(st,length,cap,f'end{i}'))
    for k,seq in enumerate(gates):
        opts,safe,maxd=m[1][k];seq.sort(key=lambda z:(z[0],z[1]))
        # In flexible mode retain the order within each direction, but let
        # CP choose interleavings (and hence reversal count and timing).
        groups=[seq] if not flexible else [[z for z in seq if z[2]['direction']==sgn] for sgn in (1,-1)]
        for ordered in groups:
            for j,(_,a,x) in enumerate(ordered):
                for l in range(j+1,len(ordered)):
                    _,b,y=ordered[l]
                    bad=np.flatnonzero(~safe[(x['direction'],x['track']),(y['direction'],y['track'])])
                    lag=int(bad[-1]+1) if len(bad) else 0
                    if l==j+1:lag=max(lag,s['gap'],x['duration']+s['switch'] if x['direction']!=y['direction'] else 0)
                    if lag>(l-j)*s['gap'] or l==j+1:md.add(T[b]>=T[a]+lag)
        if flexible:
            for _,a,x in groups[0]:
                for _,b,y in groups[1]:
                    ab=md.new_bool_var(f'before{a}_{b}')
                    # Require full clearance and the existing reversal pad;
                    # this is stricter than unrestricted collision freedom.
                    md.add(T[b]>=T[a]+x['duration']+s['switch']).only_enforce_if(ab)
                    md.add(T[a]>=T[b]+y['duration']+s['switch']).only_enforce_if(~ab)
                    md.add_hint(ab,int(x['tick']<y['tick']))
    for cut in nogoods:
        keys,values=zip(*cut) if cut else ((),())
        if keys:md.add_forbidden_assignments([T[k] for k in keys],[values])
        else:md.add_bool_or([])
    peak=md.new_int_var(0,n,'over_endpoint_peak')
    for r,ins in enumerate(I):
        if capacity:md.add_cumulative(ins,[1]*len(ins),int(K[r])+peak)
    end=md.new_int_var(0,cap,'last');md.add_max_equality(end,[T[i,j]+z['duration'] for i,row in enumerate(s['slots']) for j,z in enumerate(row)] or [0])
    if peak_limit is not None:md.add(peak<=peak_limit)
    second=sum(deviations) if near else end
    factor=(cap*len(deviations)+1) if near else cap+1
    if capacity:md.minimize(factor*peak+second)
    else:md.minimize(second)
    solver=cp_model.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.max_time_in_seconds=max(.001,seconds);solver.parameters.random_seed=0
    status=solver.solve(md); report=dict(status=solver.status_name(status),wall_s=solver.wall_time)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return None,report
    r=copy.deepcopy(s)
    for i,row in enumerate(r['slots']):
        for j,z in enumerate(row):z['tick']=solver.value(T[i,j])
    r['last_event_tick']=solver.value(end);r['late_ticks']=0;r['method']=('cp_capacity' if capacity else 'cp_time')+('_flex' if flexible else '')
    report.update(objective=solver.objective_value,bound=solver.best_objective_bound,peak_excess=solver.value(peak) if capacity else None)
    return r,report

def candidates(m,n,cap,gap,pad,deadline,switch=8,mode='peak'):
    rows=[]
    # For fair control same 4 directions, same order as V53.
    for signs in itertools.product((1,-1),repeat=len(m[0])):
        if time.perf_counter()>=deadline:break
        rows.append(schedule(m,n,cap,signs,gap,pad,switch=switch))
    if mode=='batch':
        for batch in (12,8,16):
            for signs in itertools.product((1,-1),repeat=len(m[0])):
                if time.perf_counter()>=deadline:break
                rows.append(batched(m,n,cap,signs,gap,pad,switch,batch))
    return sorted(rows,key=lambda s:(s['missing_events'],s['late_ticks'],*pressure(s,m,n,cap),s['last_event_tick']))
