"""Development only: distinguish synchronized-action duration constraints.
No complete seed is counted as strict until validated under original horizon."""
from pathlib import Path
import sys,math,time,json,numpy as np
from horizon_solver import *
from horizon_solver import _load_config
from joint_solver import plan_graph
for case in ('Warehouse_N100_i11000','Narrow_N50_i11000','Narrow_N100_i11000'):
 f=Path('outputs/v42_next/inputs')/(case+'.npz');d=load_instance(f);env=environment_from_instance(d);s,g=d['starts'],d['goals'];n=len(s)
 cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=25;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/(.25))
 graph=enhanced_build(env,s,g,cfg,.25,.75,'lanes')
 for slot in [6,7,8,9,10,11,12]:
  t=time.perf_counter();states,ticks,stats,rc=plan_graph(graph,n,cfg,stride,slot,cap*2,0,.3,1,0)
  success=len(states)>1 and np.array_equal(states[-1],np.arange(n)+n)
  rec=dict(case=case,slot=slot,cap=cap,seed_found=bool(success),simultaneous_goals=int(np.sum(states[-1]==np.arange(n)+n)) if len(states) else 0,elapsed_s=time.perf_counter()-t,search_stats=stats)
  if success:
   steps=minimum_ticks(graph[0][states[:-1]],graph[0][states[1:]],cfg,stride).max(1)
   rec.update(seed_ticks=int(ticks[-1]),compressed_ticks=int(steps.sum()))
  print(json.dumps(rec),flush=True)
