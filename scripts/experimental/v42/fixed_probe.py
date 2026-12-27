"""Same weighted roadmap planner, frozen map/seed, changed arrival caps only.
V41 cap is ceil(initial RRT path arrival to fine dt), not a feasibility proof.
"""
from roadmap_probe import *
from scripts.run_benchmark import _load_config
from src.rrt_star import RRTStar
from src.geometry import time_align_paths
def fixed_caps(file):
    d=load_instance(file); e=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    rng=np.random.default_rng(0);deadline=time.perf_counter()+5
    oracle=FCLOracle(e,cfg.r_agent,deadline)
    paths=[RRTStar(e,a,b,cfg.r_agent,cfg.rrt_max_iter,cfg.rrt_step_size,cfg.rrt_goal_bias,cfg.rrt_neighbor_radius,rng,deadline,oracle).plan() for a,b in zip(d['starts'],d['goals'])]
    p,ts,T=time_align_paths(paths,cfg.dt,cfg.v_max)
    caps=np.array([(np.flatnonzero(np.linalg.norm(q-g,axis=1)>1e-9)[-1]+1)*cfg.dt if np.any(np.linalg.norm(q-g,axis=1)>1e-9) else 0 for q,g in zip(p,d['goals'])])
    return caps
if __name__=='__main__':
    for f in sys.argv[1:]:
        file=pathlib.Path(f);caps=fixed_caps(file)
        p=here/f'{file.stem}_roadmap_v3_distance_0_relaxed.npz';extra={}
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                q=z['paths'];goal=q[:,-1]
                arr=np.array([(np.flatnonzero(np.linalg.norm(a-b,axis=1)>1e-9)[-1]+1)*.01 if np.any(np.linalg.norm(a-b,axis=1)>1e-9) else 0 for a,b in zip(q,goal)])
            extra={'relaxed_agents_arriving_after_fixed_cap':int(np.sum(arr>caps+1e-9)),
                   'relaxed_max_overrun_s':float(np.max(arr-caps)),
                   'fixed_cap_max_s':float(np.max(caps)),
                   'fixed_cap_mean_s':float(np.mean(caps))}
        x=run(file,fixed=caps);x.update(extra);x['fixed_caps_s']=caps.tolist()
        print(json.dumps(x),flush=True)
