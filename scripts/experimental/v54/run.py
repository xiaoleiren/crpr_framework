"""Serial end-to-end matched experiments. External audit separate from
the measured timed worker; strict success requires both."""
import argparse,json,os,subprocess,time,sys,hashlib,platform
from pathlib import Path
from src.instances import load_instance
HERE=Path(__file__).resolve().parent

def job(p,mode,out,seed,budget):
    name=p.stem+'_'+mode+'_s'+str(seed)
    traj=out/(name+'.npz');progress=out/(name+'_progress.json')
    if traj.exists() or progress.exists():raise FileExistsError(name)
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',V44_TERMINAL_PRUNE='0')
    if mode=='v53':script=HERE.parent/'v53'/'fragment_solver.py';extra=[]
    elif mode=='v51release_staggered':script=HERE.parent/'v51'/'witness_solver.py';extra=['--mode','release','--graph','staggered']
    elif mode.startswith('roll'):script=HERE/'rolling_solver.py';extra=['--mode',mode[-1]]
    else:script=HERE/'capacity_solver.py';extra=['--mode',mode]
    cmd=[sys.executable,str(script),str(p),'--seed',str(seed),'--budget',str(budget),'--output',str(traj),'--progress',str(progress)]+extra
    r=dict(instance=p.stem,hash=load_instance(p)['instance_hash'],input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mode=mode,seed=seed,wall_budget=budget,command=cmd)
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
        try:
            c=subprocess.run([sys.executable,str(HERE.parent/'v47/audit_horizon.py'),str(p),str(traj)],env=env,capture_output=True,text=True,timeout=60)
            r['audit']=json.loads(c.stdout.strip().splitlines()[-1]) if c.returncode==0 else {'audit_pass':False,'error':c.stderr}
        except Exception as e:r['audit']={'audit_pass':False,'error':str(e)}
    r['strict_external_success']=bool(r['timed_success'] and r.get('audit',{}).get('strict_audit_pass'))
    with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    w=r.get('worker',{})
    print(p.stem,mode,round(r['external_elapsed_s'],3),r['strict_external_success'],w.get('status'),w.get('max_agents_planned'),w.get('best_fragments'),flush=True)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--modes',default='v53,peak,peakjoint');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5);a.add_argument('files',nargs='+',type=Path);x=a.parse_args()
    x.out.mkdir(parents=True,exist_ok=False)
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for d in ('v44','v45','v46','v47','v48','v49','v50','v51','v52','v53','v54') for p in (HERE.parent/d).glob('*') if p.suffix in ('.py','.cpp','.so')}
    (x.out/'protocol.json').write_text(json.dumps(dict(cases=[dict(file=str(p),hash=load_instance(p)['instance_hash'],sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in x.files],modes=x.modes.split(','),seed=x.seed,budget=x.budget,sources=sources,platform=platform.platform(),python=sys.version),indent=2))
    for i,p in enumerate(x.files):
        for mode in x.modes.split(',')[::(-1 if i%2 else 1)]:job(p,mode,x.out,x.seed,x.budget)
