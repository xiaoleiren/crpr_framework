"""Joint discrete event scheduling with exact conservative continuous conflicts.
Complete for fixed routes, fixed move durations, integer departures, and the
conservative pair predicate if CP-SAT terminates with INFEASIBLE/OPTIMAL.
No claim of continuous-space completeness.
"""
from __future__ import annotations
import ctypes, pathlib, math, time
import numpy as np
from ortools.sat.python import cp_model
HERE=pathlib.Path(__file__).parent
kernel=ctypes.CDLL(str(HERE/'offset_kernel.so'))
I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
F=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
U=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
kernel.forbidden_offsets.argtypes=[F,I,I,I,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,U]
kernel.forbidden_offsets.restype=None

def forbidden_masks(samples,durations,pairs,stride,diam):
    d=np.array(durations,np.int32);p=np.ascontiguousarray(pairs,np.int32)
    width=2*int(d.max(initial=1))+1
    off=np.r_[0,np.cumsum([len(q) for q in samples])].astype(np.int32)
    m=np.zeros((len(p),width),np.uint8)
    if len(p):kernel.forbidden_offsets(np.ascontiguousarray(np.concatenate(samples)),off,d,p,len(p),stride,width,diam,m)
    return m,width//2

def schedule(xy, paths, hints, cfg, stride, cap, cutoff, expand, fixed=(), seed=0, cores=False):
    """paths: list of arrays of distinct consecutive waypoint ids; hints:
    list of per-edge departure hints (or None). All waits explicitly modeled."""
    clock=time.perf_counter();model=cp_model.CpModel();bs=cfg.dt*stride
    diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    own=[];u=[];v=[];ed=[];bounds=[];samples=[];hvec=[];route_vars=[]
    wown=[];wp=[];arr=[];dep=[];ab=[];db=[]
    fixed=set(fixed)
    act=[model.NewBoolVar(f"agent_{i}") for i in range(len(paths))] if cores else None
    if cores:model.AddAssumptions(act)
    for i,ids in enumerate(paths):
        pts=xy[ids];L=np.linalg.norm(np.diff(pts,axis=0),axis=1)
        vel=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max))
        Tmin=2*vel/cfg.a_max+(L-vel**2/cfg.a_max).clip(0)/vel
        dur=np.maximum(1,np.ceil(Tmin/bs-1e-12)).astype(int)
        if sum(dur)>cap:return None,dict(status='route_exceeds_horizon',agent=i)
        early=np.r_[0,np.cumsum(dur)[:-1]];late=cap-np.cumsum(dur[::-1])[::-1]
        vv=[];bb=[];offset=len(ed)
        for k,dd in enumerate(dur):
            lo,hi=int(early[k]),int(late[k]);h=None if hints[i] is None else int(hints[i][k])
            if i in fixed:
                if h is None:raise ValueError('fixed route needs departure times')
                lo=hi=h
            a=model.NewIntVar(lo,hi,f's{i}_{k}');vv.append(a);bb.append((lo,hi))
            if h is not None and lo<=h<=hi and lo!=hi:model.AddHint(a,h)
            if k:model.Add(a>=vv[k-1]+int(dur[k-1]))
            own.append(i);u.append(pts[k]);v.append(pts[k+1]);ed.append(int(dd));bounds.append((lo,hi));hvec.append(a)
            samples.append(expand(xy,np.array(ids[k:k+2]),np.array([0,dd]),stride,cfg))
        route_vars.append((vv,dur))
        for k in range(len(ids)):
            at=0 if k==0 else vv[k-1]+int(dur[k-1]);dt=cap if k==len(dur) else vv[k]
            aa=(0,0) if k==0 else tuple(x+int(dur[k-1]) for x in bb[k-1])
            dd=(cap,cap) if k==len(dur) else bb[k]
            wown.append(i);wp.append(pts[k]);arr.append(at);dep.append(dt);ab.append(aa);db.append(dd)
    own=np.array(own);wown=np.array(wown);u=np.array(u);v=np.array(v);ed=np.array(ed);bounds=np.array(bounds);wp=np.array(wp);ab=np.array(ab);db=np.array(db)
    movable=~np.isin(own,list(fixed));wmovable=~np.isin(wown,list(fixed))
    # Pairwise disjunction with bounds pruning. Terms are integer affine
    # expressions; the literal is created only when neither order is implied.
    counts=dict(move_move=0,move_wait=0,wait_wait=0,disjunctions=0,impossible=0)
    def disj(x,y,xlo,xhi,ylo,yhi,kind,ia,ib):
        # x <= 0 or y <= 0
        if xhi<=0 or yhi<=0:return
        counts[kind]+=1
        guard=[act[int(ia)],act[int(ib)]] if cores else []
        if xlo>0 and ylo>0:model.AddBoolOr([]).OnlyEnforceIf(guard);counts['impossible']+=1
        elif xlo>0:model.Add(y<=0).OnlyEnforceIf(guard)
        elif ylo>0:model.Add(x<=0).OnlyEnforceIf(guard)
        else:
            b=model.NewBoolVar('');model.Add(x<=0).OnlyEnforceIf(guard+[b]);model.Add(y<=0).OnlyEnforceIf(guard+[b.Not()]);counts['disjunctions']+=1
    # move-move: broad phase spatial bbox and possible temporal overlap.
    mn=np.minimum(u,v);mx=np.maximum(u,v)
    pairs=[]
    for a in range(len(ed)):
        js=np.arange(a+1,len(ed))
        ok=(own[js]!=own[a])&(movable[a]|movable[js])&(bounds[js,0]<=bounds[a,1]+ed[a])&(bounds[js,1]+ed[js]>=bounds[a,0])
        ok &= np.all((mn[js]<=mx[a]+diam)&(mx[js]>=mn[a]-diam),axis=1)
        pairs.extend((a,int(b)) for b in js[ok])
    masks,mid=forbidden_masks(samples,ed,pairs,stride,diam)
    for k,(a,b) in enumerate(pairs):
        low=int(bounds[b,0]-bounds[a,1]);high=int(bounds[b,1]-bounds[a,0])
        bad=np.flatnonzero(masks[k])-mid;bad=bad[(bad>=low)&(bad<=high)]
        if not len(bad):continue
        intervals=[];cur=low
        for j in bad:
            j=int(j)
            if cur<j:intervals.append([cur,j-1])
            cur=j+1
        if cur<=high:intervals.append([cur,high])
        guard=[act[int(own[a])],act[int(own[b])]] if cores else []
        if intervals:model.AddLinearExpressionInDomain(hvec[b]-hvec[a],cp_model.Domain.FromIntervals(intervals)).OnlyEnforceIf(guard)
        else:model.AddBoolOr([]).OnlyEnforceIf(guard);counts['impossible']+=1
        counts['move_move']+=1
    # move-wait: use inflated distance and analytic monotone time inverse.
    for a in range(len(ed)):
        vec=v[a]-u[a];L=float(np.linalg.norm(vec));unit=vec/L
        z=wp-u[a];projection=z@unit;dist2=np.maximum(0,np.sum(z*z,axis=1)-projection**2)
        half=np.sqrt(np.maximum(0,diam**2-dist2));low=projection-half;high=projection+half
        ok=(wown!=own[a])&(movable[a]|wmovable)&(dist2<=diam**2)&(high>=0)&(low<=L)&(ab[:,0]<=bounds[a,1]+ed[a])&(db[:,1]>=bounds[a,0])
        speed=min(cfg.v_max,math.sqrt(L*cfg.a_max));tr=speed/cfg.a_max;accdist=.5*speed*tr;T=2*tr+max(0,L-2*accdist)/speed
        def inv(z):
            z=min(L,max(0.,z))
            return (math.sqrt(2*z/cfg.a_max) if z<accdist else T-math.sqrt(2*(L-z)/cfg.a_max) if z>L-accdist else tr+(z-accdist)/speed)*ed[a]/T
        lo,hi=map(int,bounds[a])
        for b in np.flatnonzero(ok):
            ent=math.ceil(inv(low[b])-1e-9)-1;ext=math.floor(inv(high[b])+1e-9)+1
            # depart wait before entry, or arrive at wait after exit
            disj(dep[b]-hvec[a]-ent,hvec[a]+ext-arr[b],
                 int(db[b,0])-hi-ent,int(db[b,1])-lo-ent,lo+ext-int(ab[b,1]),hi+ext-int(ab[b,0]),'move_wait',own[a],wown[b])
    # wait-wait (instantaneous occupancies included).
    for a in range(len(wp)):
        js=np.arange(a+1,len(wp))
        ok=(wown[js]!=wown[a])&(wmovable[a]|wmovable[js])&(np.sum((wp[js]-wp[a])**2,axis=1)<=diam**2)&(ab[js,0]<=db[a,1])&(db[js,1]>=ab[a,0])
        for b in js[ok]:
            disj(dep[a]+1-arr[b],dep[b]+1-arr[a],int(db[a,0])+1-int(ab[b,1]),int(db[a,1])+1-int(ab[b,0]),int(db[b,0])+1-int(ab[a,1]),int(db[b,1])+1-int(ab[a,0]),'wait_wait',wown[a],wown[b])
    prep=time.perf_counter()-clock
    r=dict(counts=counts,moves=len(ed),waits=len(wp),pair_candidates=len(pairs),fixed=len(fixed),prep_s=prep)
    remain=cutoff-time.perf_counter()
    if remain<=0:return None,dict(r,status='build_timeout')
    solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=remain;solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
    # Hints from valid partial solution guide the search, not hard constraints.
    solver.parameters.cp_model_probing_level=0
    status=solver.Solve(model)
    r.update(status=solver.StatusName(status),solver_s=solver.WallTime(),branches=solver.NumBranches(),conflicts=solver.NumConflicts())
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        if cores and status==cp_model.INFEASIBLE:
            by_index={a.Index():i for i,a in enumerate(act)};r['core']=[by_index[k] for k in solver.SufficientAssumptionsForInfeasibility() if k in by_index]
        return None,r
    result=[]
    for ids,(vv,dur) in zip(paths,route_vars):
        ii=[int(ids[0])];tt=[0]
        for k,(a,d) in enumerate(zip(vv,dur)):
            x=solver.Value(a)
            if x>tt[-1]:ii.append(ii[-1]);tt.append(x)
            ii.append(int(ids[k+1]));tt.append(x+int(d))
        result.append((np.array(ii,np.int32),np.array(tt,np.int32)))
    return result,r
