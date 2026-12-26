"""Prepare a frozen corpus and run resumable, paired SWEVO revision experiments."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import pandas as pd
from scripts.run_benchmark import _load_config, _run_single
from scripts.external_baseline import run_external
from src.instances import make_instance, load_instance

MAPS = ("Narrow", "Office", "Warehouse")
# Pilot IDs do not overlap the formal evaluation.
PROFILES = {
    "smoke": (("Narrow",), (2,), range(20000,20001), range(1)),
    "pilot": (MAPS, (20,50,100), range(10000,10003), range(2)),
    "full": (MAPS, (20,50,80,100), range(20), range(5)),
    "ablation": (MAPS, (50,), range(20), range(5)),
    "external": (MAPS, (50,100), range(20), range(5)),
}
ARMS = {"full","random_matched","random_single","no_repair","no_relink","subset_repair"}

def prepare(root, profile, cfg):
    root = Path(root)
    maps, sizes, ids, _ = PROFILES[profile]
    cases = []
    for env, n, idx in itertools.product(maps,sizes,ids):
        file = root/"instances"/f"{env}_N{n}_i{idx}.npz"
        make_instance(file,env,n,idx,cfg)
        cases.append(file)
    return cases

def execute(root, profile, cfg, arms, adapters, timeout):
    root = Path(root)
    cases = prepare(root,profile,cfg)
    seeds = PROFILES[profile][3]
    # Different parameters and adapter commands cannot silently reuse old runs.
    protocol = dict(config=cfg, profile=profile, arms=arms, adapters=adapters, timeout_s=timeout,
                    cases=[load_instance(f)["instance_hash"] for f in cases],
                    implementation=implementation_hash())
    key = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    out = root/"runs"/f"{profile}_{key}"
    out.mkdir(parents=True,exist_ok=True)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2,sort_keys=True))
    rows = out/"rows"; rows.mkdir(exist_ok=True)
    for file in cases:
        case = load_instance(file)
        env, idx, n = case["env_name"], case["instance_id"], len(case["starts"])
        for arm in arms:
            for seed in seeds:
                dest = rows/f"{file.stem}_{arm}_s{seed}.json"
                if dest.exists(): continue
                row = _run_single(env,n,idx,seed,{**cfg,"timeout_s":timeout,"ablation":arm,
                    "_instance_file":str(file),"_artifact_dir":str(out/"trajectories")})
                row.update(method="CR-PR",ablation=arm,instance_hash=case["instance_hash"],
                           env_name=env,instance_id=idx,n_agents=n,seed=seed)
                write_row(dest,row)
        for method, spec in adapters.items():
            for seed in ([0] if spec.get("deterministic",False) else seeds):
                dest = rows/f"{file.stem}_{method}_s{seed}.json"
                if dest.exists(): continue
                row = run_external(file,spec["command"],method,timeout,seed,
                                   trajectory_out=out/"trajectories"/(dest.stem+".npz"))
                row.update(ablation=method)
                write_row(dest,row)
    export(out)
    return out

def implementation_hash():
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for path in sorted([*root.glob("src/*.py"), *root.glob("scripts/*.py")]):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()

def write_row(dest,row):
    temporary = dest.with_suffix(".tmp")
    temporary.write_text(json.dumps(row,indent=2,default=str))
    temporary.replace(dest)

def export(out):
    records = [json.loads(p.read_text()) for p in sorted((out/"rows").glob("*.json"))]
    pd.DataFrame(records).to_csv(out/"raw_runs.csv",index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","run"])
    p.add_argument("--root",default="outputs/swevo")
    p.add_argument("--profile",choices=PROFILES,default="pilot")
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--arms",default="full",help="Comma-separated CR-PR variants; none for external only")
    p.add_argument("--adapters",help="JSON object mapping method to command array and deterministic flag")
    p.add_argument("--timeout-s",type=float,default=5.)
    a=p.parse_args()
    cfg=_load_config(a.config)
    if a.action=="prepare":
        print(f"Prepared {len(prepare(a.root,a.profile,cfg))} frozen instances")
        return
    arms=[] if a.arms=="none" else a.arms.split(",")
    if any(x not in ARMS for x in arms) or len(set(arms))!=len(arms): p.error("Invalid arms")
    adapters=json.loads(Path(a.adapters).read_text()) if a.adapters else {}
    for name,spec in adapters.items():
        if not name.replace("-","").replace("_","").isalnum() or name in ARMS: p.error("Invalid method name")
        if not isinstance(spec.get("command"),list) or not spec["command"] or not all(isinstance(x,str) for x in spec["command"]):
            p.error("Adapter command must be a nonempty string array")
    if a.timeout_s<=0 or not (arms or adapters): p.error("Positive timeout and at least one method required")
    print(execute(a.root,a.profile,cfg,arms,adapters,a.timeout_s))

if __name__=="__main__":
    main()
