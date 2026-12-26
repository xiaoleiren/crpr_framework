"""Execute an external native solver via a documented NPZ adapter contract.

Adapter command receives --instance, --output, --timeout-s, --seed. It must
write uniform-time Cartesian disc trajectories (paths, dt) in an NPZ. Any
grid/roadmap construction, native search and conversion happen inside the
timed subprocess. This harness does NOT implement CBSH2/EECBS/LaCAM/CCBS/LNS2.
"""
from __future__ import annotations
import argparse, json, subprocess, time, tempfile
from pathlib import Path
import numpy as np
from src.environment import Environment
from src.geometry import Rectangle, compute_makespan
from src.objective import sum_of_costs
from src.validation import validate_trajectory
from src.config import CRPRConfig
from scripts.run_benchmark import DEFAULT_CONFIG
import hashlib
from src.instances import load_instance

def run_external(instance, command, method, timeout_s, seed, trajectory_out=None):
    instance=Path(instance).resolve()
    with np.load(instance,allow_pickle=False) as data:
        starts=data['starts']; goals=data['goals']; bounds=data['bounds']
        radius=float(data['radius']); dt=float(data['dt'])
        rectangles=[Rectangle(*r) for r in data['rectangles']]
        frozen = "instance_hash" in data.files
        vmax = float(data["v_max"]) if "v_max" in data.files else DEFAULT_CONFIG["v_max"]
        amax = float(data["a_max"]) if "a_max" in data.files else DEFAULT_CONFIG["a_max"]
    case = load_instance(instance) if frozen else None
    env=Environment('external',*bounds,rectangles)
    cfg=CRPRConfig.from_mapping({**DEFAULT_CONFIG,'dt':dt,'r_agent':radius,'timeout_s':timeout_s,'v_max':vmax,'a_max':amax})
    result=dict(method=method,seed=seed,success=False,strict_success=False,status='failure',
        instance_hash=hashlib.sha256(starts.tobytes()+goals.tobytes()).hexdigest(),
        n_agents=len(starts),timeout_ms=timeout_s*1000)
    if case is not None:
        result.update(instance_hash=case["instance_hash"],env_name=case["env_name"],instance_id=case["instance_id"])
    with tempfile.TemporaryDirectory() as tmp:
        # Supply identical raw geometry ONLY: no solution/warm-start leakage to whole planners.
        raw=Path(tmp)/'instance.npz'; output=Path(tmp)/'solution.npz'
        np.savez(raw,starts=starts,goals=goals,bounds=bounds,radius=radius,dt=dt,
                 rectangles=np.array([[r.xmin,r.ymin,r.xmax,r.ymax] for r in rectangles]).reshape(-1,4),v_max=vmax,a_max=amax)
        t=time.perf_counter()
        try:
            process=subprocess.run([*command,'--instance',str(raw),'--output',str(output),
                   '--timeout-s',str(timeout_s),'--seed',str(seed)],timeout=timeout_s,
                   capture_output=True,text=True)
            native_ms=(time.perf_counter()-t)*1000
            result.update(native_ms=native_ms,returncode=process.returncode,stderr=process.stderr[-2000:])
            if process.returncode or not output.exists():
                result['status']='native_failure'
            else:
                with np.load(output,allow_pickle=False) as data:
                    paths=data['paths']
                    for key in ("native_success","native_cost","native_cost_kind","native_status"):
                        if key in data.files:
                            result[key] = data[key].item()
                    if float(data['dt'])!=dt:
                        raise ValueError('Adapter must convert onto the requested time grid')
                validation_start=time.perf_counter()
                metrics=validate_trajectory(paths,starts,goals,env,cfg)
                result.update(metrics,validation_ms=(time.perf_counter()-validation_start)*1000)
                if metrics['valid_output']:
                    soc=sum_of_costs(paths)
                    result.update(soc=soc,soc_ratio=soc/max(np.linalg.norm(starts-goals,axis=1).sum(),1e-9),
                                  makespan=compute_makespan(paths,goals,dt))
                result['success']=bool(metrics['geometry_ok'] and metrics['endpoint_ok'])
                result['strict_success']=result['success'] and metrics['kinematic_ok']
                if result.get('native_success') is False:
                    result.update(success=False,strict_success=False)
                result['status']='success' if result['success'] else 'invalid'
        except subprocess.TimeoutExpired:
            result['status']='timeout'
        except (OSError,ValueError,KeyError) as exc:
            result.update(status='adapter_error',error=str(exc))
        ms=(time.perf_counter()-t)*1000
        result['t_e2e_ms']=ms
        if ms>timeout_s*1000:
            result.update(success=False,strict_success=False,status='timeout')
        # Artifact persistence is not part of search/validation time.
        if trajectory_out is not None and output.exists():
            import shutil
            dest = Path(trajectory_out)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(output,dest)
            result["trajectory_file"] = str(dest)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--instance',required=True)
    p.add_argument('--method',required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--timeout-s',type=float,default=5)
    p.add_argument('--result',required=True)
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    if not cmd: p.error('provide an adapter command after --')
    result=run_external(a.instance,cmd,a.method,a.timeout_s,a.seed)
    Path(a.result).write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
