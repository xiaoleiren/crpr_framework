"""Fixed-geometry compatibility screening before temporal master.
Proof of pair incompatibility from a finite, exact timing DP is valid only
for the two specific routes and original grid, never for arbitrary routes.
Finite candidate selection is a relaxation; strict full retiming required."""
import argparse,ctypes,itertools,json,sys,time
from pathlib import Path
import numpy as np
from ortools.sat.python import cp_model
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'));sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import Route,expand,native_plan,reverse_graph,ReverseReservationCache,validate_save
from roadmap_probe import fp
from geometry_retime import template,solve_template
from retime_oracle import bfs_pair
from retime_diagnostics import loadgeom
lib=ctypes.CDLL(str(HERE/'pair_retime_kernel.so'))
up=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.pair_earliest.argtypes=[fp,up,ctypes.c_int,fp,up,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double]
lib.pair_earliest.restype=ctypes.c_int

def geometry(p,xy,cfg,stride):
    t=template(p);nodes=np.array([t[0][0]]+[v for u,v,_,du in t],np.int32);ticks=np.r_[0,np.cumsum([du for u,v,_,du in t])].astype(np.int32)
    samples=expand(xy,nodes,ticks,stride,cfg);wait=np.zeros(ticks[-1]+1,np.uint8);wait[ticks]=1
    return samples,wait,int(ticks[-1])

def ear(a,b,cfg,stride):
    return lib.pair_earliest(*a,*b,stride,2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9,cfg.v_max,cfg.dt*stride)

def cover(n,edges,deadline):
    m=cp_model.CpModel();x=[m.new_bool_var(f'x{i}') for i in range(n)]
    for i,j in edges:m.add(x[i]+x[j]>=1)
    m.minimize(sum(x));s=cp_model.CpSolver();s.parameters.num_search_workers=1;s.parameters.max_time_in_seconds=max(.001,deadline-time.perf_counter())
    rc=s.solve(m);return dict(status=s.status_name(rc),selected=[i for i in range(n) if s.value(x[i])] if rc in (cp_model.OPTIMAL,cp_model.FEASIBLE) else None,bound=s.best_objective_bound)

def solve(file,geomfile,out,budget=60,expand_cores=False):
    t0=time.perf_counter();deadline=t0+budget
    d,cfg,g,cap,stride,_,order,score=initialize(file,'staggered');n=len(order);nom=loadgeom(geomfile,g,cfg,stride)
    G={i:[geometry(p,g[0],cfg,stride)] for i,p in nom.items()};C={i:[p] for i,p in nom.items()}
    cache={};bad=[];struct=[];checks=0;cross=[]
    def pair(i,a,j,b):
        nonlocal checks
        if i>j:i,j,a,b=j,i,b,a
        key=i,a,j,b
        if key not in cache:
            cache[key]=ear(G[i][a],G[j][b],cfg,stride);checks+=1
        return cache[key]
    for i,j in itertools.combinations(range(n),2):
        v=pair(i,0,j,0)
        if v<0:struct.append((i,j))
        if v<0 or v>cap:bad.append((i,j))
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN_INITIAL_PAIR_SCAN',checks=checks)
    cv=cover(n,bad,min(deadline,time.perf_counter()+2));sv=cover(n,struct,min(deadline,time.perf_counter()+2))
    report=dict(instance=Path(file).stem,hash=d['instance_hash'],budget_s=budget,all_pairs=checks,bad_pairs=bad,structural_pairs=struct,cover_H=cv,cover_unbounded=sv,initial_scan_s=time.perf_counter()-t0,strict_success=False,attempts=[])
    # Recheck a stratified subset against separate NumPy/BFS implementation.
    for i,j in struct[:5]+[k for k,v in [(k,cache[k[0],0,k[1],0]) for k in itertools.combinations(range(n),2)] if v>=0][:3]:
        b=bfs_pair(g[0],[template(nom[i]),template(nom[j])],cfg,stride,G[i][0][-1]+G[j][0][-1],min(deadline,time.perf_counter()+2))
        val=pair(i,0,j,0)
        cross.append(dict(owners=[i,j],native=val,oracle=b))
        if b['status']!='UNKNOWN' and (val<0)!=(b['status']=='INFEASIBLE'):raise RuntimeError('pair DP/BFS mismatch')
        if b['status']=='FEASIBLE' and val!=b['ticks']:raise RuntimeError('earliest mismatch')
    report['crosschecks']=cross
    if not cv['selected'] and bad:report['status']='UNKNOWN_COVER';return report
    # Only owners in a proved cover get new routes. Existing geometric
    # generator is reused against actual blocking-owner paths, not invented
    # artificial obstacles. Other candidates stay fixed.
    rg,perm=reverse_graph(g,n);rev=ReverseReservationCache(g,rg,perm,cap,stride,cfg)
    for i in cv['selected'] or []:
        blockers=[b if a==i else a for a,b in bad if i in (a,b)]
        groups=[blockers]+[[j] for j in blockers]+[[]]
        seen={tuple((u,v) for u,v,_,_ in template(nom[i]))}
        for group in groups:
            for back in (False,True):
                if len(C[i])>=4 or time.perf_counter()>=deadline-.4:break
                book={j:nom[j] for j in group};stop=min(deadline-.3,time.perf_counter()+.15)
                if back:q,st,rc,_=rev.plan(i,n,book,stop)
                else:q,st,rc,_=native_plan(g,i,n,cap,stride,book,cfg,stop,sipp=True)
                if q is None:continue
                sig=tuple((u,v) for u,v,_,_ in template(q))
                if sig in seen:continue
                seen.add(sig);C[i].append(q);G[i].append(geometry(q,g[0],cfg,stride))
            if len(C[i])>=4:break
    report['initial_candidate_counts']={i:len(v) for i,v in C.items()}
    final='UNKNOWN';nogoods=[];seen_generation=set();exclusion_count=0
    def generate(core):
        added=0;events=[]
        # An assumption core is sufficient, not necessarily minimum. Use
        # candidate-pair exclusions to target reservations within that core.
        ranked=sorted(core,key=lambda i:(len(C[i]),-sum(1 for j in core if j!=i for a,b in itertools.product(range(len(C[i])),range(len(C[j]))) if (lambda v:v<0 or v>cap)(pair(i,a,j,b))),i))
        for i in ranked:
            if len(C[i])>=8 or added>=8 or sum(map(len,C.values()))>=180:continue
            options=[]
            for j in core:
                if j==i:continue
                for b in range(len(C[j])):
                    blocked=sum((lambda v:v<0 or v>cap)(pair(i,a,j,b)) for a in range(len(C[i])))
                    if blocked:options.append((blocked,j,b))
            options.sort(reverse=True);groups=[[(j,b)] for _,j,b in options[:16]]
            if options:
                unique={}
                for _,j,b in options:unique.setdefault(j,b)
                groups=[list(unique.items())]+groups
            old={tuple((u,v) for u,v,_,_ in template(q)) for q in C[i]}
            count=0
            for group in groups:
                for back in (False,True):
                    key=(i,tuple(group),back)
                    if key in seen_generation:continue
                    seen_generation.add(key)
                    if time.perf_counter()>=deadline-1.5 or count>=2 or len(C[i])>=8:break
                    book={j:C[j][b] for j,b in group};stop=min(deadline-1.3,time.perf_counter()+.12)
                    if back:q,st,rc,_=rev.plan(i,n,book,stop)
                    else:q,st,rc,_=native_plan(g,i,n,cap,stride,book,cfg,stop,sipp=True)
                    if q is None:continue
                    sig=tuple((u,v) for u,v,_,_ in template(q))
                    if sig in old:continue
                    old.add(sig);C[i].append(q);G[i].append(geometry(q,g[0],cfg,stride));added+=1;count+=1
                    events.append(dict(owner=i,candidate=len(C[i])-1,book=group,reverse=back))
                if count>=2 or len(C[i])>=8:break
        return added,events
    for it in range(15 if expand_cores else 5):
        remaining=deadline-time.perf_counter()
        if remaining<1.5:break
        md=cp_model.CpModel();V={(i,a):md.new_bool_var(f'c{i}_{a}') for i in C for a in range(len(C[i]))}
        A={i:md.new_bool_var(f'owner{i}') for i in C}
        for i in C:
            vv=[V[i,a] for a in range(len(C[i]))]
            md.add(sum(vv)==1).only_enforce_if(A[i]);md.add(sum(vv)==0).only_enforce_if(~A[i])
        md.add_assumptions(list(A.values()))
        exclusion_count=0;complete=True
        for i,j in itertools.combinations(range(n),2):
            for a,b in itertools.product(range(len(C[i])),range(len(C[j]))):
                v=pair(i,a,j,b)
                if v<0 or v>cap:md.add(V[i,a]+V[j,b]<=1);exclusion_count+=1
                if time.perf_counter()>=deadline-.1:complete=False;break
            if not complete:break
        if not complete:final='UNKNOWN_PAIR_SCREEN';break
        for chosen in nogoods:md.add(sum(V[i,a] for i,a in chosen.items())<=n-1)
        md.minimize(sum((10000*(a>0)+G[i][a][-1])*v for (i,a),v in V.items()))
        sol=cp_model.CpSolver();sol.parameters.num_search_workers=1;sol.parameters.max_time_in_seconds=min(3.,max(.01,deadline-time.perf_counter()-1.2))
        rc=sol.solve(md);row=dict(master=sol.status_name(rc),candidate_total=sum(map(len,C.values())),exclusions=exclusion_count);report['attempts'].append(row)
        if rc==cp_model.INFEASIBLE:
            idx={v.index:i for i,v in A.items()};core=[idx[k] for k in sol.sufficient_assumptions_for_infeasibility() if k in idx]
            row['sufficient_owner_core']=core
            final='INFEASIBLE_CANDIDATE_LIBRARY'
            if not expand_cores or not core:break
            added,events=generate(core);row.update(added=added,generation=events)
            if not added:break
            continue
        if rc not in (cp_model.FEASIBLE,cp_model.OPTIMAL):break
        chosen={i:next(a for a in range(len(C[i])) if sol.value(V[i,a])) for i in C}
        row['changed']=[i for i,a in chosen.items() if a>0];row['chosen']=chosen
        current={i:C[i][a] for i,a in chosen.items()}
        p,r=solve_template(d,cfg,g,cap,stride,{'slots':[[] for _ in C]},current,None,min(deadline-1.2,time.perf_counter()+max(3.,(deadline-time.perf_counter())*.55)),False)
        row['retime']=r
        if p is not None:
            validate_save(p,g,d,cfg,stride,deadline,str(out),report)
            final='FEASIBLE' if report['strict_success'] else 'VALIDATION_FAILED';break
        if r['status']=='INFEASIBLE_FIXED_GEOMETRY':nogoods.append(chosen);final='INFEASIBLE_FIXED_GEOMETRY'
        else:final='UNKNOWN_RETIME';break
    report.update(candidate_counts={i:len(v) for i,v in C.items()},checks=checks,exclusions=exclusion_count,nogoods=len(nogoods))
    if final=='INFEASIBLE_FIXED_GEOMETRY':final='UNRESOLVED_AFTER_SELECTION_NOGOODS'
    report.update(status=final,elapsed_s=time.perf_counter()-t0)
    return report

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--geom',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--budget',type=float,default=60);a.add_argument('--expand-cores',action='store_true');x=a.parse_args()
    r=solve(x.file,x.geom,x.out.with_suffix('.npz'),x.budget,x.expand_cores);x.out.write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k not in ('bad_pairs','structural_pairs','crosschecks','attempts','candidate_counts')},flush=True)
