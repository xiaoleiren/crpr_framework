from pathlib import Path
import json,os,sys,time,subprocess,argparse,hashlib
from src.instances import load_instance
HERE=Path(__file__).resolve().parent
def job(p,mode,out,seed=0,budget=5.,extra=()):
    name=p.stem+'_'+mode+'_s'+str(seed);traj=out/(name+'.npz');progress=out/(name+'_progress.json')
    if traj.exists() or progress.exists():raise FileExistsError(name)
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    script=HERE.parent/'v43'/'solver.py' if mode=='v43_subset' else (HERE/'solver.py' if mode.startswith('fast') else (HERE/'hybrid.py' if mode.startswith('hybrid') else HERE/'causal.py'))
    cmd=[sys.executable,str(script),str(p),'--seed',str(seed),'--budget',str(budget),'--output',str(traj),'--progress',str(progress)]+list(extra)
    r=dict(instance=p.stem,hash=load_instance(p)['instance_hash'],mode=mode,seed=seed,wall_budget=budget,command=cmd)
    t=time.perf_counter();cmd+=['--absolute-deadline',str(t+budget-.12)]
    try:
        c=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=budget)
        r.update(external_elapsed_s=time.perf_counter()-t,returncode=c.returncode,stderr=c.stderr)
        try:r['worker']=json.loads(c.stdout.strip().splitlines()[-1])
        except Exception:r['stdout']=c.stdout
        r['timed_success']=bool(c.returncode==0 and r['external_elapsed_s']<=budget and r.get('worker',{}).get('strict_success') and traj.exists())
    except subprocess.TimeoutExpired as e:r.update(external_elapsed_s=time.perf_counter()-t,timed_success=False,status='external_timeout',stdout=str(e.stdout or ''),stderr=str(e.stderr or ''))
    if progress.exists():r['progress']=json.loads(progress.read_text())
    if r['timed_success']:
        c=subprocess.run([sys.executable,str(HERE.parent/'v43/audit.py'),str(p),str(traj)],env=env,capture_output=True,text=True,timeout=60)
        try:r['audit']=json.loads(c.stdout.strip().splitlines()[-1]) if c.returncode==0 else {'audit_pass':False,'error':c.stderr}
        except Exception:r['audit']={'audit_pass':False,'error':c.stderr}
    r['strict_external_success']=bool(r['timed_success'] and r.get('audit',{}).get('audit_pass'))
    with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    w=r.get('worker',{});print(p.stem,mode,round(r['external_elapsed_s'],3),r['strict_external_success'],w.get('max_agents_planned'),w.get('candidate_plans'),flush=True)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--mode',required=True);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5);a.add_argument('files',nargs='+',type=Path);a.add_argument('--extra',nargs=argparse.REMAINDER,default=[]);v=a.parse_args()
    v.out.mkdir(parents=True,exist_ok=True)
    for p in v.files:job(p,v.mode,v.out,v.seed,v.budget,v.extra)
