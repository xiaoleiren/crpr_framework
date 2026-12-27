from joint_schedule import *
from joint_schedule import _load_config
from horizon_solver import routes_from_joint
def scan(file,output,seed0=0,number=40,budget=5.):
 t0=time.perf_counter();d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
 best=10**9;choice=None
 for kind,sp,slot in [('lanes',.5,9),('lanes',.75,13),('express',.75,9),('lanes',.5,7)]:
  graph=express_graph(env,s,g,cfg,bs)[0] if kind=='express' else enhanced_build(env,s,g,cfg,bs,sp,'lanes')
  for seed in range(seed0,seed0+number):
   if time.perf_counter()-t0>budget-.8:break
   st,ts,stats,rc=plan_graph(graph,n,cfg,stride,slot,cap*2,seed,.13,1,0);full=len(st)>1 and np.array_equal(st[-1],np.arange(n)+n);m=int(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1).sum()) if len(st)>1 else None
   rec=dict(kind=kind,spacing=sp,slot=slot,seed=seed,full=bool(full),fine_ticks=m,goals=stats.get('max_simultaneous_goals'),elapsed=time.perf_counter()-t0)
   with open(output,'a') as f:f.write(json.dumps(rec)+'\n')
   if full and m<best:
    best=m;choice=(graph,st,rec)
    if m<=cap*stride:
     tt=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1))].astype(np.int32);r={};q=routes_from_joint(graph,st,tt,cfg,1)
     validate_save(q,graph,d,cfg,1,t0+budget,output+'.success.npz',r);print(rec,r,flush=True);return
 if choice is not None:
  graph,st,rec=choice;np.savez(output+'.best_seed.npz',nodes=graph[0],states=st,instance_hash=d['instance_hash']);print('best',rec,flush=True)
if __name__=='__main__':scan(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]))
