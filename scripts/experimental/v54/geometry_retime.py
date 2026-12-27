"""Lazy exact finite-grid retiming of a fixed *complete geometry*.
Movement durations/edges fixed; all starts and waits variable. Collisions
yield exact conditional action-pair constraints, not heuristic global cuts.
No feasible full paths => no strict success; CP unknown != infeasible."""
from pathlib import Path
import argparse,sys,time,json,itertools
import numpy as np
from ortools.sat.python import cp_model
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'));sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from region_schedule import model,decompose,schedule
from capacity_schedule import pressure
from reassign import improve
from fragments import assemble,piece,fast_clash,Piece
from light_support import Route,expand,validate_save
from joint_repair import first_hit,action

def complete_geometry(file,deadline):
    d,cfg,g,cap,stride,_,order,score=initialize(file,'staggered');n=len(order);m=model(d,g,cfg,stride,cap)
    ss=[schedule(m,n,cap,z,3,5,switch=8) for z in itertools.product((1,-1),repeat=len(m[0]))]
    valid=sorted([s for s in ss if decompose(s,m,g,n,cap,stride,cfg)],key=lambda s:pressure(s,m,n,cap))
    logs=[]
    for s in valid:
        z=improve(s,m,g,n,cap,stride,cfg,min(deadline,time.perf_counter()+4.),max_swaps=80)
        if z is None:continue
        s,(tasks,transits,anchors),paths,failed,unknown,rep=z
        logs.append(dict(orientation=s['firsts'],pressure=pressure(s,m,n,cap),report=rep,complete=len(paths),total=len(tasks)))
        if len(paths)==len(tasks):
            return (d,cfg,g,cap,stride,m,s,assemble(n,tasks,transits,paths,g,cfg,stride,cap)),logs
    return None,logs

def template(p):
    moves=[]
    for u,v,a,b in zip(p.ids[:-1],p.ids[1:],p.ticks[:-1],p.ticks[1:]):
        if u!=v:moves.append((int(u),int(v),int(a),int(b-a)))
    return moves

def solve_template(d,cfg,g,cap,stride,s,geom,delta,deadline,keep_gate_order=True,progress=None):
    t0=time.perf_counter();n=len(geom);paths={i:template(p) for i,p in geom.items()}
    md=cp_model.CpModel();V={};moves={};waits={};seen=set();constraints=0
    # Every real start and goal remains occupied in the implicit waits.
    for i,route in paths.items():
        last=0;node=i
        for j,(u,v,t,du) in enumerate(route):
            assert node==u
            a=max(0,t-delta) if delta is not None else 0;b=min(cap-du,t+delta) if delta is not None else cap-du
            var=md.new_int_var(a,b,f'm{i}_{j}');V[i,j]=var
            md.add(var>=last);md.add_hint(var,t)
            moves[i,j]=(piece(i,g[0],[u,v],[0,du],stride,cfg),var,du)
            waits[i,j]=(node,last,var)
            node=v;last=var+du
        assert node==i+n
        waits[i,len(route)]=(node,last,cap)
    if keep_gate_order:
        events={}
        for i,row in enumerate(s['slots']):
            for z in row:
                matched=[j for j,(u,v,t,du) in enumerate(paths[i]) if (u,v,t)==(z['entry'],z['exit'],z['tick'])]
                assert len(matched)==1
                events.setdefault(z['gate'],[]).append((z,(i,matched[0])))
        for seq in events.values():
            seq.sort(key=lambda q:q[0]['tick'])
            for (a,u),(b,v) in zip(seq,seq[1:]):
                lag=max(s['gap'],a['duration']+s['switch'] if a['direction']!=b['direction'] else 0)
                md.add(V[v]>=V[u]+lag)
    # For an active piece, materialize at a proposed start tick.
    def shift(p,t):
        return Piece(p.owner,p.ids,p.ticks+t,p.samples)
    def disjunction(a,b):
        nonlocal constraints
        lit=md.new_bool_var(f'cut{constraints}');constraints+=1
        md.add(a).only_enforce_if(lit);md.add(b).only_enforce_if(~lit)
    def cut(ka,kb):
        nonlocal constraints
        if ka[0]=='w' and kb[0]=='m':ka,kb=kb,ka
        key=tuple(sorted((ka,kb)))
        if key in seen:return
        seen.add(key)
        a=ka[1:];b=kb[1:]
        if ka[0]==kb[0]=='m':
            p,x,du=moves[a];q,y,dv=moves[b]
            bad=[k for k in range(-dv,du+1) if fast_clash(p,shift(q,k),stride,cfg)]
            for k in bad:md.add(y-x!=k);constraints+=1
        elif ka[0]==kb[0]=='w':
            _,a0,a1=waits[a];_,b0,b1=waits[b]
            # Contacting stationary nodes must never share even an endpoint.
            disjunction(a1<=b0-1,b1<=a0-1)
        else:
            p,x,du=moves[a];node,b0,b1=waits[b]
            for k in range(du+1):
                q=piece(b[0],g[0],[node],[k],stride,cfg)
                if fast_clash(p,q,stride,cfg):disjunction(b1<=x+k-1,b0>=x+k+1)
                if k<du:
                    q=piece(b[0],g[0],[node,node],[k,k+1],stride,cfg)
                    if fast_clash(p,q,stride,cfg):disjunction(b1<=x+k,b0>=x+k+1)
    def build(vals):
        active={};routes={}
        for i,r in paths.items():
            p=[];ids=[i];ticks=[0];at=0;node=i
            for j,(u,v,_,du) in enumerate(r):
                t=vals[i,j]
                # Zero-duration waits correspond to exact endpoint occupancy.
                w=piece(i,g[0],[node,node],[at,t],stride,cfg) if t>at else piece(i,g[0],[node],[at],stride,cfg)
                p.append((('w',i,j),w))
                if t>at:ids.append(node);ticks.append(t)
                q=shift(moves[i,j][0],t);p.append((('m',i,j),q));ids.append(v);ticks.append(t+du);at=t+du;node=v
            q=piece(i,g[0],[node,node],[at,cap],stride,cfg) if cap>at else piece(i,g[0],[node],[cap],stride,cfg)
            p.append((('w',i,len(r)),q))
            active[i]=p
            ids=np.array(ids,np.int32);ticks=np.array(ticks,np.int32)
            routes[i]=Route(ids,ticks,expand(g[0],ids,ticks,stride,cfg))
        return routes,active
    def conflicts(routes,active):
        pairs=0;before=len(seen)
        # Cheap full-route clash, then precise overlapping action pairs.
        # Full route samples are padded at goals to H.
        full={i:Piece(i,np.r_[p.ids,p.ids[-1]],np.r_[p.ticks,cap],np.ascontiguousarray(p.samples[np.minimum(np.arange(cap*stride+1),len(p.samples)-1)])) for i,p in routes.items()}
        for i,j in itertools.combinations(routes,2):
            if time.perf_counter()>=deadline:return pairs,len(seen)-before,False
            if not fast_clash(full[i],full[j],stride,cfg):continue
            pairs+=1
            for ka,a in active[i]:
                for kb,b in active[j]:
                    if max(a.begin,b.begin)>min(a.end,b.end):continue
                    if fast_clash(a,b,stride,cfg):cut(ka,kb)
        return pairs,len(seen)-before,True
    rows=[];status='UNKNOWN';best=n*(n-1)//2+1;answer=None
    # Initial nominal geometry is valid within all delta bounds and already
    # gives a large batch of geometric conflict information.
    vals={(i,j):p[2] for i,r in paths.items() for j,p in enumerate(r)}
    for it in range(200):
        if time.perf_counter()>=deadline-.03:break
        r,active=build(vals);pairs,new,complete=conflicts(r,active)
        if complete:best=min(best,pairs)
        rows.append(dict(iteration=it,pairs=pairs,new_action_pairs=new,total_action_pairs=len(seen),constraints=constraints,complete_scan=complete))
        if progress:Path(progress).write_text(json.dumps(dict(delta=delta,iterations=len(rows),best_pairs=best,action_pairs=len(seen))))
        if not complete:break
        if pairs==0:
            answer=r;status='FEASIBLE';break
        if not new:raise RuntimeError('model returned a previously forbidden collision')
        solver=cp_model.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=0
        solver.parameters.max_time_in_seconds=max(.001,deadline-time.perf_counter()-.02)
        rc=solver.solve(md);rows[-1].update(cp_status=solver.status_name(rc),cp_wall=solver.wall_time)
        if rc==cp_model.INFEASIBLE:status='INFEASIBLE_FIXED_GEOMETRY';break
        if rc not in (cp_model.OPTIMAL,cp_model.FEASIBLE):break
        vals={key:solver.value(v) for key,v in V.items()}
        md.clear_hints()
        for k,v in V.items():md.add_hint(v,vals[k])
    return answer,dict(delta_ticks=delta,keep_gate_order=keep_gate_order,status=status,best_pairs=best,elapsed_s=time.perf_counter()-t0,iterations=rows,action_pairs=len(seen),constraints=constraints,moves=len(moves))

def main():
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',type=Path,required=True);a.add_argument('--budget',type=float,default=30);a.add_argument('--deltas',default='1,2,4,8,all');a.add_argument('--free-order',action='store_true');x=a.parse_args()
    x.out.mkdir(parents=True,exist_ok=False)
    with (x.out/'runs.jsonl').open('x') as f:
        for file in x.files:
            z,logs=complete_geometry(file,time.perf_counter()+20.)
            f.write(json.dumps(dict(instance=Path(file).stem,type='geometry_preparation',logs=logs,found=z is not None))+'\n');f.flush()
            if z is None:continue
            d,cfg,g,cap,stride,m,s,geom=z
            np.savez_compressed(x.out/(Path(file).stem+'_geometry.npz'),nodes=g[0],offsets=np.r_[0,np.cumsum([len(p.ids) for p in geom.values()])],ids=np.concatenate([p.ids for p in geom.values()]),ticks=np.concatenate([p.ticks for p in geom.values()]),stride=stride)
            for dd in x.deltas.split(','):
                delta=None if dd=='all' else int(dd);deadline=time.perf_counter()+x.budget
                p,r=solve_template(d,cfg,g,cap,stride,s,geom,delta,deadline-1.2,not x.free_order)
                r.update(instance=Path(file).stem,hash=d['instance_hash'],diagnostic_budget=x.budget,strict_success=False)
                if p is not None:
                    traj=x.out/(Path(file).stem+'_'+dd+'.npz')
                    validate_save(p,g,d,cfg,stride,deadline,str(traj),r)
                f.write(json.dumps(r)+'\n');f.flush()
                print(r['instance'],delta,r['status'],r['best_pairs'],r['action_pairs'],r['elapsed_s'],r['strict_success'],flush=True)
if __name__=='__main__':main()
