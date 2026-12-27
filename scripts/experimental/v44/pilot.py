"""Frozen paired pilot: one independent instance per map/size, seed=0.
Not a formal benchmark or multiple-seed performance estimate.
"""
from pathlib import Path
import json,hashlib,argparse
from src.instances import make_instance,load_instance
from roadmap_probe import _load_config
from dev_runner import job,HERE
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False)
    cfg=_load_config('config_v41.yaml');rows=[]
    for env in ('Narrow','Office','Warehouse'):
        for n in (50,100):
            p=out/'inputs'/f'{env}_N{n}_i14001.npz';make_instance(p,env,n,14001,cfg);rows.append((env,n,p,load_instance(p)['instance_hash']))
    protocol=dict(instance_policy='new independent ID14001; one per condition; matched hashes; exploratory',
        budget=5.,seed=0,primary='V44 optimized kernel, lightweight config import, capacity-aware roadmaps + V43 subset repair; no terminal prune, macro, retime, hybrid or PR',
        control='V43 frozen subset solver on standard roadmap',
        job_order='alternate V43-first and V44-first per instance; no concurrent runs',
        cases=[dict(map=e,n=n,path=str(p),hash=h) for e,n,p,h in rows],
        source_sha256={str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for v in ('v43','v44') for p in sorted((HERE.parent/v).iterdir()) if p.suffix in ('.py','.cpp')},
        config_sha256=hashlib.sha256(Path('config_v41.yaml').read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for k,(env,n,p,h) in enumerate(rows):
        args=['--sipp','--coalition','--order','cut' if env=='Narrow' else 'bottleneck']
        if env=='Narrow':args+=['--cut-repair']
        jobs=[('v43_subset',args),('fast_lanes',args+['--graph','lanes'])]
        if k%2:jobs=jobs[::-1]
        for mode,extra in jobs:job(p,mode,out,0,5.,extra)
if __name__=='__main__':main()
