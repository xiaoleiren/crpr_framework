"""Frozen, planner-independent benchmark instances."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from src.environment import Environment
from src.geometry import Rectangle

FIELDS = ("starts", "goals", "bounds", "rectangles", "radius", "dt", "v_max", "a_max")

def instance_hash(data):
    h = hashlib.sha256()
    for name in FIELDS:
        a = np.ascontiguousarray(data[name], dtype="<f8")
        h.update(name.encode() + b"\0")
        h.update(str(a.shape).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()

def make_instance(path, env_name, n_agents, instance_id, cfg):
    env = Environment.build(env_name)
    starts, goals = env.sample_start_goal(n_agents, cfg["r_agent"], instance_id)
    data = dict(starts=starts, goals=goals, bounds=env.bounds,
        rectangles=np.array([[r.xmin,r.ymin,r.xmax,r.ymax] for r in env.obstacles]).reshape(-1,4),
        radius=cfg["r_agent"], dt=cfg["dt"], v_max=cfg["v_max"], a_max=cfg["a_max"],
        env_name=env.name, instance_id=instance_id)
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
    if any(not np.isfinite(data[k]).all() for k in FIELDS):
        raise ValueError("Nonfinite geometry")
    if any(float(data[k]) <= 0 for k in ("radius","dt","v_max","a_max")):
        raise ValueError("Invalid physical parameters")
    data.update(env_name=str(data["env_name"]), instance_id=int(data["instance_id"]),
                instance_hash=str(data["instance_hash"]))
    return data

def environment_from_instance(data):
    return Environment(data["env_name"], *data["bounds"], [Rectangle(*r) for r in data["rectangles"]])
