"""Development-only structured search over action length and tie-breaking."""
from pathlib import Path
import time, json, math, numpy as np
from horizon_solver import *
from horizon_solver import _load_config
from joint_solver import plan_graph
for case in ('Warehouse_N100_i11000','Narrow_N50_i11000','Narrow_N100_i11000'):
    f=Path('outputs/v42_next/inputs')/(case+'.npz');d=load_instance(f);env=environment_from_instance(d);s,g=d['starts'],d['goals'];n=len(s)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=25;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/.25)
    graph=enhanced_build(env,s,g,cfg,.25,.75,'lanes')
    for seed in range(6):
        for slot in (7,8,9,10):
            t=time.perf_counter();states,ticks,stats,rc=plan_graph(graph,n,cfg,stride,slot,cap*2,seed,.15,1,0)
            complete=len(states)>1 and np.array_equal(states[-1],np.arange(n)+n)
            rec=dict(case=case,slot=slot,seed=seed,cap_fine_ticks=cap*stride,complete=bool(complete),simultaneous_goals=int(np.sum(states[-1]==np.arange(n)+n)) if len(states) else 0,elapsed_s=time.perf_counter()-t)
            if complete:
                steps=minimum_ticks(graph[0][states[:-1]],graph[0][states[1:]],cfg,1).max(1)
                rec.update(fine_ticks=int(steps.sum()),coarse_ticks=int(ticks[-1]))
            print(json.dumps(rec),flush=True)
