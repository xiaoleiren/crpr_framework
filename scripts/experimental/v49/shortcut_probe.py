from joint_schedule import *
from joint_schedule import _load_config
from horizon_solver import routes_from_joint
from joint_shortcut import shortcut
def run(file,out,seconds=6):
 t0=time.perf_counter();d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs);graph=enhanced_build(env,s,g,cfg,bs,.5,'lanes');seeds=[]
 for k in range(32):
  if time.perf_counter()>t0+seconds-1:break
  st,ts,stats,rc=plan_graph(graph,n,cfg,stride,9,cap*2,k,.13,1,0)
  if rc>1 and np.array_equal(st[-1],np.arange(n)+n):
   ticks=int(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1).sum());seeds.append((ticks,k,st))
 for ticks,k,st in sorted(seeds,key=lambda x:x[0]):
  if time.perf_counter()>t0+seconds-.6:break
  t=time.perf_counter();q,ts,r=shortcut(graph,st,cfg,env,min(t0+seconds-.6,t+.2));r.update(seed=k,elapsed_s=time.perf_counter()-t)
  with open(out,'a') as f:f.write(json.dumps(r)+'\n')
  if ts[-1]<=cap*stride:
   log={};validate_save(routes_from_joint(graph,q,ts,cfg,1),graph,d,cfg,1,t0+seconds,out+'.success.npz',log)
   if log.get('strict_success'):print(r,log,flush=True);return
if __name__=='__main__':run(sys.argv[1],sys.argv[2],float(sys.argv[3]))
