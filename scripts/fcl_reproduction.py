"""Run isolated paired FCL/analytic reconstruction trials; pilot != v39 data.

Every trial is a fresh process with the same frozen geometry and solver seed.
The solver uses a 5 s end-to-end deadline by default. Pilot IDs are disjoint
from the formal profile, which uses the paper's 20 instances x 20 seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from scripts.revision_suite import implementation_hash
from scripts.run_benchmark import _load_config, _run_single
from src.config import CRPRConfig
from src.instances import load_instance, make_instance, instance_seed

MAPS = ("Narrow", "Office", "Warehouse")
SIZES = (20,50,80,100)
PROFILES = {
    "smoke": (("Narrow",), (2,), (20000,), (0,)),
    "pilot": (MAPS, SIZES, (10000,), (0,1)),
    "full": (MAPS, SIZES, range(20), range(20)),
}
# Historical values quoted from the supplied v39 manuscript, Tables
# full_succ and full_time. They are reference values, NOT reproduced logs.
V39 = {
    "Narrow": {20:(98.,45.),50:(93.,158.),80:(89.,275.),100:(85.,405.)},
    "Office": {20:(99.5,38.),50:(95.,144.),80:(93.,265.),100:(90.5,395.)},
    "Warehouse": {20:(99.8,43.),50:(90.,170.),80:(91.5,300.),100:(89.,430.)},
}


def safe_json(o):
    if isinstance(o, dict): return {k:safe_json(v) for k,v in o.items()}
    if isinstance(o, (list,tuple)): return [safe_json(v) for v in o]
    if isinstance(o, (float,np.floating)) and not math.isfinite(o): return None
    if isinstance(o, np.generic): return o.item()
    return o


def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(safe_json(data),sort_keys=True,indent=2,allow_nan=False))
    tmp.replace(path)


def trial(args):
    case=load_instance(args.case)
    cfg=json.loads(Path(args.config_json).read_text())
    env, n, idx=case["env_name"],len(case["starts"]),case["instance_id"]
    row=_run_single(env,n,idx,args.seed,{**cfg,"collision_backend":args.backend,
        "_instance_file":str(args.case),**({"_artifact_dir":args.artifacts} if args.artifacts else {})})
    write_json(Path(args.result),row)


def summarize(rows):
    """Conditional means only among successes; no invented 5000 ms means."""
    frame=pd.DataFrame(rows)
    records=[]
    for (backend,env,n),g in frame.groupby(["collision_backend","env_name","n_agents"]):
        successes=g[g["success"]==True]
        by_instance=g.groupby("instance_id")["success"].mean()
        ref=V39.get(env,{}).get(int(n),(None,None))
        def mean(name):
            return float(pd.to_numeric(successes[name],errors="coerce").mean()) if len(successes) and name in successes else None
        rate=100*float(by_instance.mean())
        records.append(dict(collision_backend=backend,env_name=env,n_agents=n,
            instances=len(by_instance),trials=len(g),successes=len(successes),success_pct=rate,
            success_std_pct=100*float(by_instance.std(ddof=1)) if len(by_instance)>1 else None,
            strict_successes=int(g["strict_success"].fillna(False).sum()),
            mean_success_t_res_ms=mean("t_res_ms"),mean_success_t_e2e_ms=mean("t_e2e_ms"),
            mean_success_soc_ratio=mean("soc_ratio"),
            timeouts=int((g["status"]=="timeout").sum()),
            oracle_disagreements=int((g["status"]=="oracle_disagreement").sum()),
            v39_reported_success_pct=ref[0],v39_reported_t_res_ms=ref[1],
            descriptive_success_delta_pp=rate-ref[0] if ref[0] is not None else None))
    return pd.DataFrame(records)


def run(args):
    backends=args.backends.split(",") if args.backends else (
        ["fcl"] if args.profile=="full" else ["analytic","fcl"])
    if len(set(backends))!=len(backends) or not set(backends)<={"analytic","fcl"} or not backends:
        raise ValueError("Invalid backend list")
    cfg=_load_config(args.config)
    cfg["timeout_s"]=args.timeout_s
    cfg["map_profile"]="v39_reconstruction"
    if args.timeout_s<=0: raise ValueError("Positive timeout required")
    CRPRConfig.from_mapping(cfg)
    fcl_version=None
    if "fcl" in backends:
        from src.fcl_backend import fcl_version as v
        fcl_version=v()
    maps,sizes,ids,seeds=PROFILES[args.profile]
    output=Path(args.output).resolve()
    cases=[]
    for env,n,idx in itertools.product(maps,sizes,ids):
        file=output/"instances"/f"{env}_N{n}_i{idx}.npz"
        make_instance(file,env,n,idx,cfg)
        case=load_instance(file)
        cases.append(dict(file=str(file),env_name=env,n_agents=n,instance_id=idx,
                          instance_seed=instance_seed(env,n,idx,cfg["map_profile"]),
                          instance_hash=case["instance_hash"]))
    cpu=platform.processor()
    try:
        cpu=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    except (OSError,StopIteration): pass
    protocol=dict(profile=args.profile,source="reconstructed v39-like; not original corpus",
        config=cfg,backends=backends,seeds=list(seeds),cases=[{k:v for k,v in c.items() if k!="file"} for c in cases],
        hardware=dict(platform=platform.platform(),machine=platform.machine(),cpu=cpu),
        python=platform.python_version(),numpy=np.__version__,python_fcl=fcl_version,
        single_thread_env={"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"},
        implementation=implementation_hash())
    key=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    dest=output/"runs"/f"{args.profile}_{key}"
    write_json(dest/"protocol.json",protocol)
    write_json(dest/"config.json",cfg)
    env_vars={**os.environ,**protocol["single_thread_env"]}
    total=len(cases)*len(seeds)*len(backends)
    count=0
    for case,seed in itertools.product(cases,seeds):
        # Counterbalance backend order within each matched case.
        order=backends if seed%2==0 else backends[::-1]
        for backend in order:
            count+=1
            row_path=dest/"rows"/f'{case["env_name"]}_N{case["n_agents"]}_i{case["instance_id"]}_s{seed}_{backend}.json'
            if not row_path.exists():
                cmd=[sys.executable,"-m","scripts.fcl_reproduction","trial",
                     "--case",case["file"],"--config-json",str(dest/"config.json"),
                     "--backend",backend,"--seed",str(seed),"--result",str(row_path)]
                if args.save_trajectories:
                    cmd+=["--artifacts",str(dest/"trajectories")]
                started=time.perf_counter()
                try:
                    process=subprocess.run(cmd,env=env_vars,capture_output=True,text=True,
                                           timeout=cfg["timeout_s"]+15)
                    if process.returncode or not row_path.exists():
                        raise RuntimeError(f"Trial process failed: {row_path.name}\n{process.stderr[-3000:]}")
                except subprocess.TimeoutExpired:
                    write_json(row_path,dict(method="CR-PR",env_name=case["env_name"],
                        n_agents=case["n_agents"],instance_id=case["instance_id"],seed=seed,
                        instance_hash=case["instance_hash"],collision_backend=backend,
                        map_profile=cfg["map_profile"],success=False,strict_success=False,
                        status="timeout",error="trial process exceeded outer watchdog",
                        process_wall_ms=(time.perf_counter()-started)*1000))
            row=json.loads(row_path.read_text())
            print(f"[{count}/{total}] {row_path.stem}: {row['status']} "
                  f"e2e={row.get('t_e2e_ms','NA')} ms", flush=True)
    rows=[json.loads(p.read_text()) for p in sorted((dest/"rows").glob("*.json"))]
    assert len(rows)==total
    pd.DataFrame(rows).to_csv(dest/"raw_runs.csv",index=False)
    summarize(rows).to_csv(dest/"comparison.csv",index=False)
    print(f"Results: {dest}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("run")
    a.add_argument("--profile",choices=PROFILES,default="pilot")
    a.add_argument("--config",default="config_v39_fcl.yaml")
    a.add_argument("--output",default="outputs/fcl_reproduction")
    a.add_argument("--timeout-s",type=float,default=5.)
    a.add_argument("--backends",help="Comma-separated analytic,fcl")
    a.add_argument("--save-trajectories",action="store_true")
    b=sub.add_parser("trial")
    b.add_argument("--case",required=True)
    b.add_argument("--config-json",required=True)
    b.add_argument("--backend",required=True,choices=["analytic","fcl"])
    b.add_argument("--seed",required=True,type=int)
    b.add_argument("--result",required=True)
    b.add_argument("--artifacts")
    args=p.parse_args()
    (run if args.action=="run" else trial)(args)


if __name__=="__main__":
    main()
