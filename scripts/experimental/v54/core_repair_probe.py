"""Test existing geometry generator on certified FIXED-GEOMETRY pair cores.
All other robots omitted on purpose; output is pair-only diagnostic and
never counted as a full instance success. Original H/obstacle/endpoint model."""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'));sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import native_plan,ReverseReservationCache,reverse_graph,environment_from_instance,Pool
from geometry_retime import template
from retime_diagnostics import loadgeom
from retime_oracle import bfs_pair
from roadmap_probe import pad,validate_trajectory,FCLOracle
from solver import strict_certificate
from fragments import piece,clash

def contact(xy,route,node,cfg,stride,owner):
    return any(clash(piece(owner,xy,[u,v],[0,du],stride,cfg),
        piece(1-owner,xy,[node,node],[0,du],stride,cfg),stride,cfg) for u,v,t,du in route)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--geom',type=Path,required=True);a.add_argument('--cores',type=Path,required=True);a.add_argument('--out',required=True);x=a.parse_args()
    d,cfg,g,cap,stride,_,order,score=initialize(x.file,'staggered');n=len(order)
    geom=loadgeom(x.geom,g,cfg,stride);env=environment_from_instance(d);rg,perm=reverse_graph(g,n);rev=ReverseReservationCache(g,rg,perm,cap,stride,cfg)
    cores=next(r['results'] for r in map(json.loads,x.cores.read_text().splitlines()) if r['type']=='pair_bfs' and r['instance']==Path(x.file).stem)
    with open(x.out,'x') as f:
        for core in cores:
            if core['status']!='INFEASIBLE':continue
            i,j=core['owners'];routes=[template(geom[k]) for k in (i,j)]
            unrestricted_time=sum(z[3] for route in routes for z in route)
            b=bfs_pair(g[0],routes,cfg,stride,unrestricted_time,time.perf_counter()+3)
            row=dict(instance=Path(x.file).stem,owners=[i,j],no_idle_tick_bound=unrestricted_time,independent_pair=b,
                     contacts={'i_path_vs_j_start':contact(g[0],routes[0],j,cfg,stride,0),
                         'i_path_vs_j_goal':contact(g[0],routes[0],j+n,cfg,stride,0),
                         'j_path_vs_i_start':contact(g[0],routes[1],i,cfg,stride,1),
                         'j_path_vs_i_goal':contact(g[0],routes[1],i+n,cfg,stride,1)},attempts=[])
            for who,other in ((i,j),(j,i)):
                for back in (False,True):
                    stop=time.perf_counter()+.5
                    if back:q,st,rc,v=rev.plan(who,n,{other:geom[other]},stop)
                    else:q,st,rc,v=native_plan(g,who,n,cap,stride,{other:geom[other]},cfg,stop,sipp=True)
                    rep=dict(owner=who,reverse=back,rc=int(rc))
                    if q is not None:
                        arr=pad([q.samples,geom[other].samples]);v=validate_trajectory(arr,d['starts'][[who,other]],d['goals'][[who,other]],env,cfg)
                        fcl,_=FCLOracle(env,cfg.r_agent,time.perf_counter()+3).feasible(arr);cert=strict_certificate(arr,cfg)
                        rep.update(pair_strict=bool(fcl and v['geometry_ok'] and v['endpoint_ok'] and v['kinematic_ok'] and cert['continuous_pair_certificate']),new_route_nodes=q.ids.tolist(),new_ticks=q.ticks.tolist(),old_route_nodes=geom[who].ids.tolist())
                    row['attempts'].append(rep)
            f.write(json.dumps(row)+'\n');f.flush();print(row['owners'],row['contacts'],row['independent_pair']['status'],[(z['owner'],z['reverse'],z.get('pair_strict')) for z in row['attempts']],flush=True)
