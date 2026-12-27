import subprocess,sys,time,os,json,pathlib
root=pathlib.Path.cwd()
out=root/'outputs/v44_tail_reproduction';out.mkdir(exist_ok=False)
env=dict(os.environ,PYTHONPATH=str(root),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
cases=['Narrow_N50_i11000','Warehouse_N100_i11000','Narrow_N100_i11000','Warehouse_N50_i11000','Office_N100_i11000']
for case in cases:
 for arm in ['v43','v44_tail']:
  f=root/'outputs/v42_next/inputs'/f'{case}.npz'
  outpath=out/f'{case}_{arm}.npz'
  cli=[sys.executable,str(root/'scripts/experimental'/arm/'solver.py'),str(f),'--seed','0','--sipp','--coalition','--order','cut' if case.startswith('Narrow') else 'bottleneck','--output',str(outpath)]
  if case.startswith('Narrow'):cli+=['--cut-repair']
  t=time.perf_counter();cli+=['--absolute-deadline',str(t+4.88)]
  try:
   c=subprocess.run(cli,env=env,capture_output=True,text=True,timeout=5);elapsed=time.perf_counter()-t
   row=dict(case=case,arm=arm,wall=elapsed,returncode=c.returncode,stderr=c.stderr)
   try:row['worker']=json.loads(c.stdout.splitlines()[-1])
   except Exception:row['stdout']=c.stdout
  except subprocess.TimeoutExpired as e:row=dict(case=case,arm=arm,wall=time.perf_counter()-t,timeout=True)
  row['timed_success']=row.get('wall',100)<=5 and row.get('worker',{}).get('strict_success',False) and outpath.exists()
  if row['timed_success']:
   a=subprocess.run([sys.executable,str(root/'scripts/experimental/v43/audit.py'),str(f),str(outpath)],env=env,capture_output=True,text=True,timeout=60)
   try:row['audit']=json.loads(a.stdout.splitlines()[-1])
   except Exception:row['audit_error']=a.stderr
  print(case,arm,round(row['wall'],2),row.get('worker',{}).get('max_agents_planned'),row['timed_success'],row.get('audit',{}).get('audit_pass'),flush=True)
  with (out/'runs.jsonl').open('a') as h:h.write(json.dumps(row)+'\n')
