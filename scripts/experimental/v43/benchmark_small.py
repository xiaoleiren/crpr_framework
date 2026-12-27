"""Frozen small pilot protocol. Run from repo root with PYTHONPATH=.
External wall time includes launch, imports, graph, search, all online checks,
trajectory serialization and process exit. Offline independent primitive audit
is separate and mandatory, not credited toward deadline success.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time,hashlib
from src.instances import make_instance,load_instance
from scripts.run_benchmark import _load_config
HERE=Path(__file__).resolve().parent
def job(instance,mode,seed,out,group):
    stem=f'{group}_{instance.stem}_{mode}_{seed}'
    trajectory=out/(stem+'.npz');progress=out/(stem+'_progress.json')
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cli=[sys.executable,str(HERE/('solver.py' if mode in ('priority','subset') else 'relink.py')),str(instance),'--seed',str(seed),'--output',str(trajectory)]
    if mode in ('priority','subset'):
        cli+=['--sipp','--order','cut' if instance.stem.startswith('Narrow') else 'bottleneck','--coalition','--progress',str(progress)]
        if instance.stem.startswith('Narrow'):cli+=['--cut-repair']
        if mode=='priority':cli+=['--priority-only']
    else:cli+=['--mode',mode]
    start=time.perf_counter();row=dict(group=group,instance=instance.stem,instance_hash=load_instance(instance)['instance_hash'],mode=mode,seed=seed,deadline_s=5.)
    # Time starts before launch, not after imports. The short slack accounts
    # for serialization; actual observed process wall determines acceptance.
    cli+=['--absolute-deadline',str(start+4.88)]
    try:
        c=subprocess.run(cli,env=env,capture_output=True,text=True,timeout=max(.001,5-(time.perf_counter()-start)))
        row.update(external_elapsed_s=time.perf_counter()-start,returncode=c.returncode,stderr=c.stderr)
        try:row['worker']=json.loads(c.stdout.strip().splitlines()[-1])
        except (ValueError,IndexError):row['stdout']=c.stdout
        row['timed_success']=bool(row['external_elapsed_s']<=5 and c.returncode==0 and row.get('worker',{}).get('strict_success') and trajectory.exists())
        row['external_status']='success' if row['timed_success'] else ('overrun' if row['external_elapsed_s']>5 else 'failed')
    except subprocess.TimeoutExpired as e:
        row.update(external_elapsed_s=time.perf_counter()-start,external_status='external_timeout',timed_success=False,stdout=str(e.stdout or ''),stderr=str(e.stderr or ''))
    if progress.exists():row['progress']=json.loads(progress.read_text())
    if row['timed_success']:
        try:
            c=subprocess.run([sys.executable,str(HERE/'audit.py'),str(instance),str(trajectory)],env=env,capture_output=True,text=True,timeout=60)
            row['audit']=json.loads(c.stdout.strip().splitlines()[-1]) if c.returncode==0 else {'audit_pass':False,'error':c.stderr}
        except (ValueError,IndexError,subprocess.TimeoutExpired) as e:row['audit']={'audit_pass':False,'error':str(e)}
    row['strict_external_success']=bool(row['timed_success'] and row.get('audit',{}).get('audit_pass'))
    return row
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('outputs/v43/pilot'));a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False)
    cfg=_load_config('config_v41.yaml')
    frozen=[]
    for mp in ['Narrow','Office','Warehouse']:
        for n in (20,50):
            p=out/'inputs'/f'{mp}_N{n}_i13001.npz';make_instance(p,mp,n,13001,cfg)
            frozen.append((p,'subset',0,'fresh'))
    for name in ('Narrow_N50_i11000','Warehouse_N100_i11000','Narrow_N100_i11000','Office_N100_i11000','Warehouse_N50_i11000'):
        p=Path('outputs/v42_next/inputs')/(name+'.npz');frozen.append((p,'subset',0,'dev_recheck'))
    for name in ('Narrow_N50_i13001','Warehouse_N50_i13001'):
        p=out/'inputs'/(name+'.npz')
        for mode in ('priority','lns','relink','random'):frozen.append((p,mode,0,'ablation'))
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir() if p.suffix in ('.py','.cpp')}
    (out/'protocol.json').write_text(json.dumps(dict(jobs=[dict(instance=str(p),hash=load_instance(p)['instance_hash'],mode=m,seed=s,group=g) for p,m,s,g in frozen],code_sha256=source,deadline=5.,source_policy='frozen before any fresh 13001 run; single fixed seed; no inferential statistics'),indent=2))
    for p,m,s,g in frozen:
        row=job(p,m,s,out,g)
        with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        w=row.get('worker',{});print(g,p.stem,m,row['external_status'],row['strict_external_success'],round(row['external_elapsed_s'],3),w.get('max_agents_planned'),w.get('best_conflicts'),flush=True)
if __name__=='__main__':main()
