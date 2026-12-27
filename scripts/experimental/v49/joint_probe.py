from joint_schedule import *
from joint_schedule import _load_config
def probe(file,output):
 d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
 for kind,spacing in [('lanes',.75),('lanes',.5),('lanes',.9),('express',.75)]:
  graph=express_graph(env,s,g,cfg,bs)[0] if kind=='express' else enhanced_build(env,s,g,cfg,bs,spacing,'lanes')
  for slot in (5,7,9,11,13,16):
   for seed in (0,1):
    t=time.perf_counter();st,ts,stats,rc=plan_graph(graph,n,cfg,stride,slot,cap*2,seed,.16,1,0)
    full=len(st)>1 and np.array_equal(st[-1],np.arange(n)+n);m=int(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1).sum()) if len(st)>1 else None
    rec=dict(graph=kind,spacing=spacing,slot=slot,seed=seed,full=bool(full),fine_ticks=m,cap=cap*stride,max_goals=stats.get('max_simultaneous_goals'),elapsed=time.perf_counter()-t)
    with open(output,'a') as f:f.write(json.dumps(rec)+'\n')
    if full and m<=cap*stride:
     from horizon_solver import routes_from_joint
     tt=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1))].astype(np.int32);r={};q=routes_from_joint(graph,st,tt,cfg,1)
     validate_save(q,graph,d,cfg,1,time.perf_counter()+10,output+'.success.npz',r);print(rec,r,flush=True);return
if __name__=='__main__':probe(sys.argv[1],sys.argv[2])
