"""Independent continuous-space prioritized start-delay baseline (not CCBS/LNS2).

Plan each robot with RRT*, then schedule its entire fixed route against already
reserved routes. Waiting is only at the start, and goals stay occupied. This
incomplete baseline tests whether timing alone suffices; it does not reroute.
"""
from __future__ import annotations
import argparse
import time
import numpy as np
from src.environment import Environment
from src.geometry import Rectangle, time_align_paths, synchronized_distances
from src.collision import swept_obstacle_collision
from src.rrt_star import RRTStar
from scripts.run_benchmark import _load_config
from src.instances import obstacles_from_arrays

def hold(path, length):
    return np.concatenate((path, np.repeat(path[-1:],length-len(path),axis=0)))

def schedule(paths, radius, step, max_delay, deadline):
    reserved=[]
    for path in paths:
        found=False
        for delay in range(0,max_delay+1,step):
            if time.perf_counter()>=deadline: raise TimeoutError
            candidate=np.concatenate((np.repeat(path[:1],delay,axis=0),path))
            ok=True
            for other in reserved:
                length=max(len(candidate),len(other))
                if np.any(synchronized_distances(hold(candidate,length),hold(other,length))<2*radius-1e-12):
                    ok=False
                    break
            if ok:
                reserved.append(candidate)
                found=True
                break
        if not found: return None
    length=max(map(len,reserved))
    return np.stack([hold(p,length) for p in reserved])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--timeout-s",type=float,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--delay-step-s",type=float,default=.25)
    p.add_argument("--max-delay-s",type=float,default=10.)
    a=p.parse_args()
    if a.delay_step_s<=0 or a.max_delay_s<0: p.error("invalid delay settings")
    deadline=time.perf_counter()+a.timeout_s
    cfg=_load_config(a.config)
    with np.load(a.instance,allow_pickle=False) as d:
        starts,goals=d["starts"],d["goals"]
        env=Environment("priority_delay",*d["bounds"],obstacles_from_arrays(dict(d)))
        radius,dt,vmax=float(d["radius"]),float(d["dt"]),float(d["v_max"])
    rng=np.random.default_rng(a.seed)
    paths=[]
    try:
        for start,goal in zip(starts,goals):
            poly=RRTStar(env=env,start=start,goal=goal,agent_radius=radius,
                max_iter=cfg["rrt_max_iter"],step_size=cfg["rrt_step_size"],
                goal_bias=cfg["rrt_goal_bias"],neighbor_radius=cfg["rrt_neighbor_radius"],
                rng=rng,deadline=deadline).plan()
            path=time_align_paths([poly],dt,vmax)[0][0]
            if swept_obstacle_collision(path,env,radius): return 2
            paths.append(path)
        solution=schedule(paths,radius,max(1,round(a.delay_step_s/dt)),int(a.max_delay_s/dt),deadline)
    except (TimeoutError,RuntimeError):
        return 2
    if solution is None: return 2
    np.savez_compressed(a.output,paths=solution,dt=dt,native_success=True,
        native_cost=float(np.linalg.norm(np.diff(solution,axis=1),axis=-1).sum()),
        native_cost_kind="sum_path_length_m")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
