"""Necessary single-agent horizon lower bounds, NOT multi-agent infeasibility certificates."""
from pathlib import Path
import json,math,numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from horizon_solver import enhanced_build,CRPRConfig,_load_config,load_instance,environment_from_instance,minimum_ticks
for case in ('Narrow_N50_i11000','Narrow_N100_i11000','Warehouse_N100_i11000'):
    file=Path('outputs/v42_next/inputs')/(case+'.npz')
    d=load_instance(file);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    n=len(d['starts']);xy,off,nb,_=enhanced_build(env,d['starts'],d['goals'],cfg,.25,.75,'lanes')
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/.25)*.25
    src=np.repeat(np.arange(len(xy)),np.diff(off))
    # Rest-to-rest graph lower bound for the actual restricted graph model.
    times=minimum_ticks(xy[src],xy[nb],cfg,1)*cfg.dt
    mat=csr_matrix((times,nb,off),shape=(len(xy),len(xy)))
    ds=dijkstra(mat,directed=True,indices=np.arange(n));bounds=ds[np.arange(n),n+np.arange(n)]
    # Straight-line with rest-to-rest kinematics: lower bound in physical space.
    physical=minimum_ticks(d['starts'],d['goals'],cfg,1)*cfg.dt
    record=dict(case=case,cap_s=cap,graph_single_agent_max_s=float(bounds.max()),graph_agents_exceeding_cap=int(np.sum(bounds>cap)),physical_straight_line_discrete_max_s=float(physical.max()),graph_unreachable=int(np.sum(~np.isfinite(bounds))))
    # Counts of required crossings at each physical wall cut. No claimed
    # throughput bound: headway depends on lateral clearance and directions.
    if case.startswith('Narrow'):
        record['required_wall_cut_crossings']=[dict(x=x,left_to_right=int(np.sum((d['starts'][:,0]<x)&(d['goals'][:,0]>x))),right_to_left=int(np.sum((d['starts'][:,0]>x)&(d['goals'][:,0]<x)))) for x in (5.5,14.5)]
    print(json.dumps(record),flush=True)
