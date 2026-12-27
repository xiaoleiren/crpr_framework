"""Frozen end-to-end V55 / V51 comparison. No warm-start data in cold runs.
Each worker is externally limited; external audit does not rescue a timeout.
"""
from pathlib import Path
import argparse,json,sys,time,os,subprocess,hashlib,platform
from src.instances import load_instance
HERE=Path(__file__).resolve().parent

def job(file,mode,out,budget,seed=0,construction_seed=2):
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',V44_TERMINAL_PRUNE='0')
    dest=out/(file.stem+'_'+mode+'_s'+str(seed));result=dict(file=str(file),instance=file.stem,instance_hash=load_instance(file)['instance_hash'],input_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),mode=mode,budget=budget,seed=seed,construction_seed=construction_seed)
    if mode=='v51':
        dest.mkdir(exist_ok=False);trajectory=dest/'strict.npz';cmd=[sys.executable,str(HERE.parent/'v51/witness_solver.py'),str(file),'--seed',str(seed),'--budget',str(budget),'--output',str(trajectory),'--progress',str(dest/'progress.json'),'--mode','release','--graph','staggered']
    else:
        trajectory=dest/'strict.npz';cmd=[sys.executable,str(HERE/'lns.py'),str(file),'--out',str(dest),'--seed',str(seed),'--construction-seed',str(construction_seed),'--budget',str(budget),'--mode',mode,'--stop-at-horizon']
    t=time.perf_counter();cmd+=['--absolute-deadline',str(t+budget-.12)];result['command']=cmd
    try:
        p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=budget);result.update(external_s=time.perf_counter()-t,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
        try:result['worker']=json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:pass
        result['timed_success']=bool(p.returncode==0 and result['external_s']<=budget and result.get('worker',{}).get('strict_success') and trajectory.exists())
    except subprocess.TimeoutExpired as ex:result.update(external_s=time.perf_counter()-t,timed_success=False,status='EXTERNAL_TIMEOUT',stdout=str(ex.stdout or ''),stderr=str(ex.stderr or ''))
    if (dest/'progress.json').exists():result['progress']=json.loads((dest/'progress.json').read_text())
    if result['timed_success']:
        p=subprocess.run([sys.executable,str(HERE.parent/'v47/audit_horizon.py'),str(file),str(trajectory)],env=env,capture_output=True,text=True,timeout=90)
        result['audit']=json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode==0 else dict(strict_audit_pass=False,error=p.stderr)
    result['strict_external_success']=bool(result['timed_success'] and result.get('audit',{}).get('strict_audit_pass'))
    with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
    w=result.get('worker',{});print(file.stem,mode,budget,round(result['external_s'],3),result['strict_external_success'],w.get('status'),w.get('max_agents_planned'),result.get('progress'),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+',type=Path);a.add_argument('--out',type=Path,required=True);a.add_argument('--modes',default='random,v51');a.add_argument('--budget',type=float,default=5);a.add_argument('--seed',type=int,default=0);a.add_argument('--construction-seed',type=int,default=2);x=a.parse_args();x.out.mkdir(parents=True,exist_ok=False)
    (x.out/'protocol.json').write_text(json.dumps(dict(files=[dict(file=str(p),hash=load_instance(p)['instance_hash']) for p in x.files],modes=x.modes.split(','),budget=x.budget,seed=x.seed,construction_seed=x.construction_seed,platform=platform.platform(),source_hashes={str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for version in ('v44','v47','v51','v55') for p in (HERE.parent/version).glob('*') if p.suffix in ('.cpp','.so','.py')}),indent=2))
    for i,p in enumerate(x.files):
        for mode in x.modes.split(',')[::(-1 if i%2 else 1)]:job(p,mode,x.out,x.budget,x.seed,x.construction_seed)
if __name__=='__main__':main()
