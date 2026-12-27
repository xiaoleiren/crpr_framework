"""Independent joint-state worker for the two-worker diagnostic protocol."""
from joint_schedule import *
from joint_schedule import _load_config
from horizon_solver import routes_from_joint
from joint_shortcut import shortcut
def solve(file,seed,budget,output,deadline):
 t0=time.perf_counter();deadline=min(t0+budget,deadline);d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
 result=dict(strict_success=False,status='failed',seed=seed,instance_hash=d['instance_hash'],attempts=[])
 for spacing,slot in [(.5,9),(.65,9),(.5,7),(.75,13)]:
  graph=enhanced_build(env,s,g,cfg,bs,spacing,'lanes')
  for k in range(32):
   cutoff=deadline-.72
   if time.perf_counter()>cutoff-.02:break
   st,tt,stats,rc=plan_graph(graph,n,cfg,stride,slot,cap*2,seed+k,min(.11,cutoff-time.perf_counter()),1,0)
   full=rc>1 and np.array_equal(st[-1],np.arange(n)+n);rec=dict(spacing=spacing,slot=slot,seed=seed+k,full=bool(full),max_goals=stats.get('max_simultaneous_goals'));result['attempts'].append(rec)
   if not full:continue
   ts=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1))].astype(np.int32);rec['fine_ticks']=int(ts[-1])
   if cap*stride<ts[-1]<=cap*stride*1.15 and time.perf_counter()<cutoff-.1:
    st,ts,log=shortcut(graph,st,cfg,env,min(cutoff,time.perf_counter()+.075));rec['shortcut']=log
   if ts[-1]>cap*stride:continue
   q=routes_from_joint(graph,st,ts,cfg,1);v={}
   if validate_save(q,graph,d,cfg,1,deadline,output,v):
    result.update(v,selected='dense_joint',solution_fine_ticks=int(ts[-1]),elapsed_s=time.perf_counter()-t0)
    return result
 result['elapsed_s']=time.perf_counter()-t0;return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float,required=True);x=a.parse_args()
 print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline)),flush=True)
