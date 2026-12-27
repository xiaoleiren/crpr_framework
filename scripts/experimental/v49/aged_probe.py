from joint_schedule import *
from joint_schedule import _load_config
from horizon_solver import routes_from_joint
import ctypes
from roadmap_probe import fp,ip,lp
def probe(file,output,budget=18):
 d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
 native=ctypes.CDLL(str(HERE/'aged_joint.so'));fn=native.joint_plan;fn.argtypes=[fp,ctypes.c_int,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ip,ip,lp];fn.restype=ctypes.c_int
 t0=time.perf_counter()
 for spacing in (.5,.65,.75):
  graph=enhanced_build(env,s,g,cfg,bs,spacing,'lanes')
  for slot in (7,9,11):
   for variant in (2,3,4):
    for seed in range(4):
     if time.perf_counter()-t0>budget:return
     st=np.zeros((cap*2+1,n),np.int32);ts=np.zeros(cap*2+1,np.int32);stats=np.zeros(12,np.int64);t=time.perf_counter()
     rc=fn(graph[0],len(graph[0]),*graph[1:],n,stride,slot,cap*2,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,seed,180,4,variant,st.ravel(),ts,stats)
     full=rc>1 and np.array_equal(st[rc-1],np.arange(n)+n);m=int(minimum_ticks(graph[0][st[:rc-1]],graph[0][st[1:rc]],cfg,1).max(1).sum()) if rc>1 else None
     rec=dict(spacing=spacing,slot=slot,variant=variant,seed=seed,full=bool(full),fine_ticks=m,cap=cap*stride,max_goals=int(stats[9]),expanded=int(stats[5]),elapsed=time.perf_counter()-t)
     with open(output,'a') as f:f.write(json.dumps(rec)+'\n')
     if full and m<=cap*stride:
      tt=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:rc-1]],graph[0][st[1:rc]],cfg,1).max(1))].astype(np.int32);r={};q=routes_from_joint(graph,st[:rc],tt,cfg,1)
      validate_save(q,graph,d,cfg,1,time.perf_counter()+10,output+'.success.npz',r);print(rec,r,flush=True);return
if __name__=='__main__':probe(sys.argv[1],sys.argv[2],float(sys.argv[3]))
