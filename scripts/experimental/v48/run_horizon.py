"""Explicitly diagnostic, not 5s strict successes. Separate wall/horizon axes."""
from pathlib import Path
import os,sys,time,subprocess,json,argparse,hashlib
from src.instances import load_instance
H=Path(__file__).resolve().parent
def run(file,out,wall,factor):
    tag=f'{file.stem}_{wall:g}s_h{factor:g}'
    output=out/(tag+'.npz');prog=out/(tag+'_progress.json')
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',V44_TERMINAL_PRUNE='0')
    t=time.perf_counter();cmd=[sys.executable,str(H/'horizon_probe.py'),str(file),'--mode','macro','--budget',str(wall),'--horizon-factor',str(factor),'--output',str(output),'--progress',str(prog),'--absolute-deadline',str(t+wall-.12)]
    r=dict(file=str(file),instance_hash=load_instance(file)['instance_hash'],wall_budget=wall,horizon_factor=factor,command=cmd,formal_success=False)
    try:
        c=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=wall)
        r.update(returncode=c.returncode,external_elapsed_s=time.perf_counter()-t,stderr=c.stderr)
        try:r['worker']=json.loads(c.stdout.strip().splitlines()[-1])
        except Exception:r['stdout']=c.stdout
        if output.exists() and c.returncode==0:
            a=subprocess.run([sys.executable,str(H.parent/'v47/audit_horizon.py'),str(file),str(output)],capture_output=True,text=True,env=env,timeout=60)
            try:r['audit']=json.loads(a.stdout.strip().splitlines()[-1])
            except Exception:r['audit_error']=a.stderr
    except subprocess.TimeoutExpired as e:r.update(external_elapsed_s=time.perf_counter()-t,stderr=str(e.stderr or ''),stdout=str(e.stdout or ''),timeout=True)
    if prog.exists():r['progress']=json.loads(prog.read_text())
    with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print(tag,r.get('worker',{}).get('max_agents_planned'),r.get('worker',{}).get('diagnostic_valid'),flush=True)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=Path);a.add_argument('--out',type=Path,required=True);x=a.parse_args();x.out.mkdir(exist_ok=False,parents=True)
    (x.out/'protocol.json').write_text(json.dumps(dict(wall_horizon_pairs=[[5,2],[20,1],[20,2]],file=str(x.file),hash=load_instance(x.file)['instance_hash'],source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*') if p.suffix in ('.cpp','.py')}),indent=2))
    for wall,factor in [(5,2),(20,1),(20,2)]:run(x.file,x.out,wall,factor)
