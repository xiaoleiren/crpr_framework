"""Experimental two-worker budget-matched portfolio; distinct from the
single-worker revision benchmark. Two CPU affinities, one absolute deadline,
strict independent offline audit, all unsuccessful logs preserved."""
import pathlib,sys,os,subprocess,time,json,argparse,hashlib
from src.instances import load_instance
HERE=pathlib.Path(__file__).parent
def run(file,mode,out,budget=5):
    name=file.stem+'_'+mode;cpus=sorted(os.sched_getaffinity(0))[:2]
    if len(cpus)<2:raise RuntimeError('two CPU affinities unavailable')
    env=dict(os.environ,PYTHONPATH=str(pathlib.Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    scripts=[HERE.parent/'v47'/'portfolio_solver.py',HERE/'dense_worker.py' if mode=='dual_v49' else HERE.parent/'v47'/'portfolio_solver.py']
    start=time.perf_counter();deadline=start+budget-.12;procs=[];handles=[]
    r=dict(instance=file.stem,instance_hash=load_instance(file)['instance_hash'],mode=mode,budget=budget,cpu_affinity=cpus,workers=[])
    for j,script in enumerate(scripts):
        path=out/(name+f'_w{j}.npz');stdout=out/(name+f'_w{j}.json');err=out/(name+f'_w{j}.err')
        cmd=[sys.executable,str(script),str(file),'--seed',str(j if mode=='dual_v47' else 0),'--budget',str(budget),'--absolute-deadline',str(deadline),'--output',str(path)]
        f,g=stdout.open('w'),err.open('w');handles.extend([f,g])
        proc=subprocess.Popen(cmd,stdout=f,stderr=g,env=env,preexec_fn=lambda c=cpus[j]:os.sched_setaffinity(0,{c}))
        procs.append((proc,path,stdout,err,cmd))
    winner=None
    while time.perf_counter()<start+budget:
        for j,(p,path,stdout,err,cmd) in enumerate(procs):
            if p.poll()==0 and path.exists():
                try:w=json.loads(stdout.read_text())
                except Exception:continue
                if w.get('strict_success'):winner=j;break
        if winner is not None or all(p.poll() is not None for p,*_ in procs):break
        time.sleep(.005)
    elapsed=time.perf_counter()-start
    for p,*_ in procs:
        if p.poll() is None:p.terminate()
    for p,*_ in procs:
        try:p.wait(timeout=.05)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    for f in handles:f.close()
    for p,path,stdout,err,cmd in procs:
        try:w=json.loads(stdout.read_text())
        except Exception:w={}
        r['workers'].append(dict(command=cmd,returncode=p.returncode,result=w,stderr=err.read_text(),trajectory=str(path) if path.exists() else None))
    r.update(winner=winner,external_elapsed_s=elapsed,strict_external_success=False)
    if winner is not None and elapsed<=budget:
        p,path,*_=procs[winner]
        a=subprocess.run([sys.executable,str(HERE.parent/'v47'/'audit_horizon.py'),str(file),str(path)],env=env,capture_output=True,text=True,timeout=60)
        r['audit']=json.loads(a.stdout) if a.returncode==0 else dict(error=a.stderr)
        r['strict_external_success']=bool(r['audit'].get('strict_audit_pass'))
    with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print(file.stem,mode,round(elapsed,3),r['strict_external_success'],winner,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--out',type=pathlib.Path,required=True);a.add_argument('files',nargs='+',type=pathlib.Path);x=a.parse_args();x.out.mkdir(parents=True,exist_ok=False)
 (x.out/'protocol.json').write_text(json.dumps(dict(worker_budget=5,workers=2,files=[dict(path=str(f),hash=load_instance(f)['instance_hash']) for f in x.files],modes=['dual_v47','dual_v49']),indent=2))
 for i,file in enumerate(x.files):
  for mode in ['dual_v47','dual_v49'][::(-1 if i%2 else 1)]:run(file,mode,x.out)
