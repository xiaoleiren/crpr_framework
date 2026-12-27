"""Run isolated, sequential external diagnostics. Failure is not rescued offline."""
from pathlib import Path
import argparse,sys,time,os,json,subprocess,hashlib
from src.instances import load_instance
HERE=Path(__file__).resolve().parent.parent/'v45'
def job(p,mode,out,seed=0,budget=5.,extra=()):
    name=p.stem+'_'+mode+'_s'+str(seed);traj=out/(name+'.npz');progress=out/(name+'_progress.json')
    if traj.exists() or progress.exists():raise FileExistsError(name)
    env=dict(os.environ,PYTHONPATH=str(Path.cwd()),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',V44_TERMINAL_PRUNE='0')
    path=(HERE.parent/'v53'/'admission_solver.py' if mode in ('v53admission','v53control','v53admission_only') else HERE.parent/'v53'/'soft_fragment_solver.py' if mode in ('v53descent','v53lns','v53single') else HERE.parent/'v53'/'fragment_solver.py' if mode.startswith('v53') else HERE.parent/'v52'/'slot_solver.py' if mode.startswith('v52') else HERE.parent/'v51'/'witness_solver.py' if mode.startswith('v51') else HERE.parent/'v50'/'adaptive_solver.py' if mode.startswith('v50') else HERE.parent/'v49'/'archive_solver.py' if mode in ('v49mixed','v49archive') else HERE.parent/'v49'/'portfolio_solver.py' if mode.startswith('v49') else HERE.parent/'v48'/'cut_solver.py' if mode=='cut' else HERE.parent/'v48'/'joint_parking_solver.py' if mode=='joint_parking' else HERE.parent/'v48'/'express_solver.py' if mode=='express' else HERE.parent/'v48'/'express_parking_solver.py' if mode=='express_parking' else HERE.parent/'v48'/'parking_solver.py' if mode=='parking' else HERE.parent/'v48'/'resource_solver.py' if mode.startswith('resource_') else HERE.parent/'v48'/'portfolio_solver.py' if mode.startswith('v48') else HERE.parent/'v47'/'portfolio_solver.py' if mode.startswith('v47') else HERE.parent/'v47'/'event_solver.py' if mode.startswith('event') else HERE.parent/'v46'/'portfolio_solver.py' if mode=='portfolio' else HERE.parent/'v46'/'transaction_solver.py' if mode.startswith('transaction') else HERE/'joint_solver.py' if mode.startswith('joint') else
          HERE.parent/'v46'/'local_solver.py' if mode.startswith('local') else
          HERE.parent/'v46'/'fine_solver.py' if mode.startswith('fine') else
          HERE.parent/'v46'/'horizon_solver.py' if mode.startswith('horizon') else
          HERE.parent/'v46'/'adaptive_solver.py' if mode.startswith('adaptive') else HERE.parent/'v44'/'solver.py')
    cmd=[sys.executable,str(path),str(p),'--seed',str(seed),'--budget',str(budget),'--output',str(traj),'--progress',str(progress)]+list(extra)
    if mode.startswith('v53'):cmd+=['--mode',mode[3:]]
    if mode.startswith('v52'):cmd+=['--mode',mode[3:]]
    if mode.startswith('v51'):
        method,graph=('vote','lanes') if mode=='v51vote' else ('release','lanes') if mode=='v51release' else ('release','express') if mode=='v51release_express' else ('release','lane_long') if mode=='v51release_long' else ('release','staggered') if mode=='v51release_staggered' else ('vote','staggered') if mode=='v51vote_staggered' else ('release','center_long') if mode=='v51release_center' else ('witness_uniform','lanes') if mode=='v51uniform' else ('witness','express') if mode=='v51express' else ('witness','lane_long') if mode=='v51long' else ('witness','lanes')
        cmd+=['--mode',method,'--graph',graph]
    if mode=='v50_budget':cmd+=['--policy','periodic','--cache-reverse','--coverage-budget']
    if mode=='v50_causal':cmd+=['--policy','causal','--cache-reverse']
    if mode=='v50_cached':cmd+=['--policy','periodic','--cache-reverse']
    if mode=='v50_adaptive_cached':cmd+=['--cache-reverse']
    if mode=='v50_periodic':cmd+=['--policy','periodic']
    if mode=='v50_coverage':cmd+=['--first-pass']
    if mode=='v50_periodic_coverage':cmd+=['--policy','periodic','--first-pass']
    if mode=='v50_forward':cmd+=['--policy','forward']
    if mode=='v49mixed':cmd+=['--mixed']
    if mode=='v49_coarse':cmd+=['--spacing','.75']
    if mode=='v49_one':cmd+=['--variants','1']
    if mode in ('express','cut'):cmd+=['--mode','macro']
    if mode.startswith('resource_'):cmd+=['--mode',mode.removeprefix('resource_')]
    if mode=='v47_noquality':cmd+=['--no-quality']
    if mode=='v47_noasync':cmd+=['--no-async']
    if mode=='event_adaptive':cmd+=['--mode','1']
    if mode=='event_relaxed':cmd+=['--horizon-factor','2']
    if mode in ('joint_fixed','transaction_fixed'):cmd+=['--variant','0','--branches','1']
    if mode in ('joint_relaxed','transaction_relaxed'):cmd+=['--variant','0','--branches','1','--horizon-factor','2']
    if mode=='adaptive':cmd+=['--branches','1']
    if mode=='fast_lanes':
        cmd+=['--sipp','--coalition','--graph','lanes','--order','cut' if p.stem.startswith('Narrow') else 'bottleneck']
        if p.stem.startswith('Narrow'):cmd+=['--cut-repair']
    r=dict(instance=p.stem,hash=load_instance(p)['instance_hash'],mode=mode,seed=seed,wall_budget=budget,command=cmd.copy())
    t=time.perf_counter();cmd+=['--absolute-deadline',str(t+budget-.12)]
    try:
        c=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=budget)
        r.update(external_elapsed_s=time.perf_counter()-t,returncode=c.returncode,stderr=c.stderr)
        try:r['worker']=json.loads(c.stdout.strip().splitlines()[-1])
        except Exception:r['stdout']=c.stdout
        r['timed_success']=bool(c.returncode==0 and r['external_elapsed_s']<=budget and r.get('worker',{}).get('strict_success') and traj.exists())
    except subprocess.TimeoutExpired as e:r.update(external_elapsed_s=time.perf_counter()-t,timed_success=False,status='external_timeout',stdout=str(e.stdout or ''),stderr=str(e.stderr or ''))
    if progress.exists():r['progress']=json.loads(progress.read_text())
    diagnostic=bool(mode in ('joint_relaxed','transaction_relaxed','event_relaxed') and r.get('returncode')==0 and r.get('external_elapsed_s',budget+1)<=budget and r.get('worker',{}).get('diagnostic_valid') and traj.exists())
    if r['timed_success'] or diagnostic:
        try:
            c=subprocess.run([sys.executable,str(HERE.parent/'v47/audit_horizon.py'),str(p),str(traj)],env=env,capture_output=True,text=True,timeout=60)
            r['audit']=json.loads(c.stdout.strip().splitlines()[-1]) if c.returncode==0 else {'audit_pass':False,'error':c.stderr}
        except Exception as e:r['audit']={'audit_pass':False,'error':str(e)}
    r['strict_external_success']=bool(r['timed_success'] and r.get('audit',{}).get('strict_audit_pass'))
    r['relaxed_diagnostic_valid']=bool(diagnostic and r.get('audit',{}).get('strict_audit_pass'))
    with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    w=r.get('worker',{});print(p.stem,mode,round(r['external_elapsed_s'],3),r['strict_external_success'],w.get('simultaneous_goals'),w.get('max_agents_planned'),flush=True)
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--modes',default='joint');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5);a.add_argument('files',nargs='+',type=Path);v=a.parse_args()
    v.out.mkdir(parents=True,exist_ok=False)
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for d in ('v44','v45','v46','v47','v48','v49','v50','v51','v52','v53') for p in (HERE.parent/d).glob('*') if p.suffix in ('.py','.cpp')}
    (v.out/'protocol.json').write_text(json.dumps(dict(cases=[dict(file=str(p),hash=load_instance(p)['instance_hash']) for p in v.files],modes=v.modes.split(','),seed=v.seed,budget=v.budget,sources=sources),indent=2))
    for i,p in enumerate(v.files):
        for mode in v.modes.split(',')[::(-1 if i%2 else 1)]:job(p,mode,v.out,v.seed,v.budget)
