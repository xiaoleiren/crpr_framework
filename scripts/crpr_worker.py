"""Isolate CR-PR just like a native adapter; deadline includes process startup."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
from scripts.run_benchmark import _run_single
from src.instances import load_instance

def main():
    p=argparse.ArgumentParser()
    p.add_argument("request")
    p.add_argument("result")
    a=p.parse_args()
    r=json.loads(Path(a.request).read_text())
    case=load_instance(r["file"])
    remaining=float(os.environ["CRPR_DEADLINE_MONOTONIC"])-time.perf_counter()
    if remaining<=0: return 124
    cfg={**r["cfg"],"timeout_s":remaining,"ablation":r["arm"],
         "_instance_file":r["file"],"_artifact_dir":r["artifacts"],"_record_completion":True}
    row=_run_single(case["env_name"],len(case["starts"]),case["instance_id"],r["seed"],cfg)
    row.setdefault("completion_monotonic",time.perf_counter())
    dest=Path(a.result); temp=dest.with_suffix(".tmp")
    temp.write_text(json.dumps(row,default=str)); temp.replace(dest)
    return 0

if __name__=="__main__": raise SystemExit(main())
