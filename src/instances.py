"""Frozen, planner-independent benchmark instances."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from src.environment import Environment
from src.geometry import Circle, Rectangle

FIELDS = ("starts", "goals", "bounds", "rectangles", "radius", "dt", "v_max", "a_max")

def instance_hash(data):
    h = hashlib.sha256()
    for name in (*FIELDS, *(("circles",) if "circles" in data else ())):
        a = np.ascontiguousarray(data[name], dtype="<f8")
        h.update(name.encode() + b"\0")
        h.update(str(a.shape).encode() + b"\0")
        h.update(a.tobytes())
    if str(data.get("domain","continuous")) != "continuous":
        h.update(("domain:"+str(data["domain"])).encode())
        if "lattice_profile" in data: h.update(str(data["lattice_profile"]).encode())
    return h.hexdigest()

def instance_seed(env_name, n_agents, instance_id, profile):
    if profile == "legacy":
        return instance_id
    map_id = {"Narrow": 0, "Office": 1, "Warehouse": 2}[env_name]
    return int(np.random.SeedSequence([42, map_id, n_agents, instance_id]).generate_state(1)[0])

def sample_endpoints(env, n_agents, radius, seed, profile):
    if profile == "v39_reconstruction":
        return env.sample_start_goal(n_agents, radius, seed,
                                     min_goal_distance=0., min_pair_distance=2*radius)
    return env.sample_start_goal(n_agents, radius, seed)

def obstacle_arrays(env):
    rectangles = np.array([[r.xmin,r.ymin,r.xmax,r.ymax] for r in env.obstacles
                           if isinstance(r, Rectangle)]).reshape(-1,4)
    circles = np.array([[r.cx,r.cy,r.radius] for r in env.obstacles
                        if isinstance(r, Circle)]).reshape(-1,3)
    return dict(rectangles=rectangles, **({"circles": circles} if len(circles) else {}))

def obstacles_from_arrays(data):
    return [Rectangle(*r) for r in data["rectangles"]] + [Circle(*r) for r in data.get("circles", [])]

def make_instance(path, env_name, n_agents, instance_id, cfg, domain="continuous"):
    profile = cfg.get("map_profile", "legacy")
    env = Environment.build(env_name, profile)
    seed = instance_seed(env.name, n_agents, instance_id, profile)
    data = dict(bounds=env.bounds, domain=domain,
        **obstacle_arrays(env),
        radius=cfg["r_agent"], dt=cfg["dt"], v_max=cfg["v_max"], a_max=cfg["a_max"],
        env_name=env.name, instance_id=instance_id, map_profile=profile, instance_seed=seed)
    if domain=="continuous":
        starts, goals = sample_endpoints(env,n_agents,cfg["r_agent"],seed,profile)
    elif domain=="lattice":
        from scripts.baselines.representation import lattice_endpoints
        data["lattice_profile"]="disc_safe_v41"
        starts,goals=lattice_endpoints(data,n_agents,seed)
    else: raise ValueError("Unknown domain")
    data.update(starts=starts,goals=goals)
    data["instance_hash"] = instance_hash(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if load_instance(path)["instance_hash"] != data["instance_hash"]:
            raise ValueError(f"Refusing to overwrite different instance: {path}")
    else:
        np.savez_compressed(path, **data)
    return data["instance_hash"]

def load_instance(path):
    with np.load(path, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    if str(data["instance_hash"]) != instance_hash(data):
        raise ValueError(f"Instance hash mismatch: {path}")
    starts, goals = data["starts"], data["goals"]
    if starts.ndim != 2 or starts.shape[1] != 2 or starts.shape != goals.shape:
        raise ValueError("Invalid endpoint arrays")
    if any(not np.isfinite(data[k]).all() for k in (*FIELDS, *(("circles",) if "circles" in data else ()))):
        raise ValueError("Nonfinite geometry")
    if any(float(data[k]) <= 0 for k in ("radius","dt","v_max","a_max")):
        raise ValueError("Invalid physical parameters")
    if "circles" in data and (data["circles"].ndim != 2 or data["circles"].shape[1] != 3 or np.any(data["circles"][:,2] <= 0)):
        raise ValueError("Invalid circle geometry")
    data.update(env_name=str(data["env_name"]), instance_id=int(data["instance_id"]),
                instance_hash=str(data["instance_hash"]),domain=str(data.get("domain","continuous")))
    return data

def environment_from_instance(data):
    return Environment(data["env_name"], *data["bounds"], obstacles_from_arrays(data))
