"""Prepare a frozen corpus and run resumable, paired SWEVO revision experiments."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import os,signal,subprocess,sys,tempfile,time,importlib.util
from pathlib import Path
import pandas as pd
from scripts.run_benchmark import _load_config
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
    "targeted_pilot": (MAPS, (20,), range(11000,11001), range(1)),
    "learning_mid": (MAPS, (50,), range(11000,11001), range(1)),
    "native_pilot": (MAPS, (20,50,100), range(11000,11001), range(1)),
    "native_dense": (MAPS, (50,100), range(20), range(3)),
    "native_dense_extend": (MAPS, (50,100), range(20), range(3,5)),
    "native_light": (MAPS, (20,), range(20), range(3)),
}
ARMS = {"full","random_matched","random_single","no_repair","no_relink","subset_repair"}

def prepare(root, profile, cfg, domain="continuous"):
    root = Path(root)
    maps, sizes, ids, _ = PROFILES[profile]
    cases = []
    for env, n, idx in itertools.product(maps,sizes,ids):
        file = root/"instances"/domain/f"{env}_N{n}_i{idx}.npz"
        make_instance(file,env,n,idx,cfg,domain)
        cases.append(file)
    return cases

def run_crpr(file,cfg,arm,seed,timeout,artifacts):
    with tempfile.TemporaryDirectory() as tmp:
        request=Path(tmp)/"request.json"; result=Path(tmp)/"result.json"
        request.write_text(json.dumps(dict(file=str(file.resolve()),cfg=cfg,arm=arm,seed=seed,artifacts=str(artifacts.resolve()))))
        start=time.perf_counter()
        with subprocess.Popen([sys.executable,"-m","scripts.crpr_worker",str(request),str(result)],
                start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                env={**os.environ,"CRPR_DEADLINE_MONOTONIC":str(start+timeout),
                     "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}) as proc:
            try: stdout,stderr=proc.communicate(timeout=timeout+.25)
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                stdout,stderr=proc.communicate()
        end=time.perf_counter()
        row=json.loads(result.read_text()) if result.exists() else dict(
            status="timeout" if end-start>=timeout else "worker_error",success=False,strict_success=False,
            stderr=stderr[-2000:],stdout=stdout[-2000:])
        complete=row.pop("completion_monotonic",end)
        row.update(t_solver_e2e_ms=row.get("t_e2e_ms"),t_e2e_ms=(complete-start)*1000,
                   timeout_ms=timeout*1000,timing_scope="process_start_to_validated_output")
        if complete-start>timeout: row.update(success=False,strict_success=False,status="timeout")
        return row


def execute(root, profile, cfg, arms, adapters, timeout, domain="continuous"):
    from scripts.baselines.install import sha256
    for method,spec in adapters.items():
        if profile=="native_dense_extend" and spec.get("deterministic",False):
            raise ValueError("Extension is only for randomized methods; reuse deterministic rows")
        if domain=="continuous" and method in {"CBSH2-RTC","EECBS","LaCAM","MAPF-LNS2","ISS-MAPF-LNS"}:
            raise ValueError(f"{method}: discrete solvers require lattice corpus (no snapping)")
        if "binary_sha256" in spec:
            binary=Path(spec["command"][spec["command"].index("--binary")+1])
            if not binary.is_file() or sha256(binary)!=spec["binary_sha256"]:
                raise ValueError(f"{method}: binary missing or changed; rebuild manifest")
        if "model_sha256" in spec:
            model=Path(spec["model_path"])
            if not model.is_file() or sha256(model)!=spec["model_sha256"]:
                raise ValueError(f"{method}: model missing or changed; rebuild manifest")
        if "lightgbm_sha256" in spec:
            package=importlib.util.find_spec("lightgbm")
            if package is None or package.origin is None: raise ValueError("Missing LightGBM")
            library=Path(package.origin).parent/"lib/lib_lightgbm.so"
            if not library.is_file() or sha256(library)!=spec["lightgbm_sha256"]:
                raise ValueError("LightGBM shared library missing or changed; rebuild manifest")
    root = Path(root)
    cases = prepare(root,profile,cfg,domain)
    seeds = PROFILES[profile][3]
    # Different parameters and adapter commands cannot silently reuse old runs.
    expected_runs=len(cases)*(len(arms)*len(seeds)+sum(1 if spec.get("deterministic",False) else len(seeds) for spec in adapters.values()))
    protocol = dict(domain=domain,config=cfg, profile=profile, arms=arms, adapters=adapters, timeout_s=timeout,
                    seeds=list(seeds),expected_runs=expected_runs,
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
                row = run_crpr(file,cfg,arm,seed,timeout,out/"trajectories")
                row.update(method="CR-PR",ablation=arm,instance_hash=case["instance_hash"],
                           env_name=env,instance_id=idx,n_agents=n,seed=seed,domain=domain)
                write_row(dest,row)
                print(f"{dest.stem}: {row.get('status')}",flush=True)
        for method, spec in adapters.items():
            for seed in ([0] if spec.get("deterministic",False) else seeds):
                dest = rows/f"{file.stem}_{method}_s{seed}.json"
                if dest.exists(): continue
                row = run_external(file,spec["command"],method,timeout,seed,
                                   trajectory_out=out/"trajectories"/(dest.stem+".npz"))
                row.update(ablation=method)
                write_row(dest,row)
                print(f"{dest.stem}: {row.get('status')}",flush=True)
    if len(list(rows.glob("*.json")))!=expected_runs: raise RuntimeError("Incomplete trial matrix")
    export(out)
    return out

def implementation_hash():
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for path in sorted([*root.glob("src/*.py"), *root.glob("scripts/**/*.py")]):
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
    p.add_argument("--domain",choices=["continuous","lattice"],default="continuous")
    p.add_argument("--root",default="outputs/swevo")
    p.add_argument("--profile",choices=PROFILES,default="pilot")
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--arms",default="full",help="Comma-separated CR-PR variants; none for external only")
    p.add_argument("--only",help="Select comma-separated adapter names from manifest")
    p.add_argument("--adapters",help="JSON object mapping method to command array and deterministic flag")
    p.add_argument("--timeout-s",type=float,default=5.)
    p.add_argument("--allow-formal",action="store_true",help="Explicitly authorize a formal run after pilot review")
    a=p.parse_args()
    cfg=_load_config(a.config)
    if a.action=="prepare":
        print(f"Prepared {len(prepare(a.root,a.profile,cfg,a.domain))} frozen instances")
        return
    if a.profile not in {"smoke","pilot","native_pilot","targeted_pilot","learning_mid"} and not a.allow_formal: p.error("Formal run disabled; review pilot then explicitly pass --allow-formal")
    arms=[] if a.arms=="none" else a.arms.split(",")
    if any(x not in ARMS for x in arms) or len(set(arms))!=len(arms): p.error("Invalid arms")
    adapters=json.loads(Path(a.adapters).read_text()) if a.adapters else {}
    if a.only:
        selected=a.only.split(",")
        if any(name not in adapters for name in selected): p.error("Unknown adapter in --only")
        adapters={name:adapters[name] for name in selected}
    for name,spec in adapters.items():
        if not name.replace("-","").replace("_","").isalnum() or name in ARMS: p.error("Invalid method name")
        if not isinstance(spec.get("command"),list) or not spec["command"] or not all(isinstance(x,str) for x in spec["command"]):
            p.error("Adapter command must be a nonempty string array")
    if a.timeout_s<=0 or not (arms or adapters): p.error("Positive timeout and at least one method required")
    print(execute(a.root,a.profile,cfg,arms,adapters,a.timeout_s,a.domain))

if __name__=="__main__":
    main()
