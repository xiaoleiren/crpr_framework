"""V49 frozen candidate: bounded capacity-aware joint roadmap portfolio.
The V47 fallback shares the original absolute five-second deadline.
The independent validation and motion horizon are unchanged.
"""
from joint_schedule import *
from joint_schedule import _load_config
from horizon_solver import routes_from_joint
import importlib.util
spec=importlib.util.spec_from_file_location('v47_portfolio',HERE.parent/'v47'/'portfolio_solver.py')
v47=importlib.util.module_from_spec(spec);spec.loader.exec_module(v47)
def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,variants=32,spacing=.5,stage_budget=1.18):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=cfg.dt*stride;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='v49_portfolio',strict_success=False,status='failed',cap_ticks=cap,stage_attempts=[])
    # Focus this new policy on the diagnosed one-lane environment at
    # moderate population density. High-density failure not yet solved.
    if str(d['env_name']).lower().startswith('narrow') and n<=50:
        graph=enhanced_build(env,s,g,cfg,bs,spacing,'lanes');stage_end=min(t0+stage_budget,deadline-.85)
        for k in range(variants):
            if time.perf_counter()>stage_end-.017:break
            st,tt,stats,rc=plan_graph(graph,n,cfg,stride,9,cap*2,seed+k,min(.13,max(.001,stage_end-time.perf_counter())),1,0)
            full=len(st)>1 and np.array_equal(st[-1],np.arange(n)+n)
            rec=dict(internal_seed=seed+k,full=bool(full),max_goals=stats.get('max_simultaneous_goals'),native_code=rc)
            r['stage_attempts'].append(rec)
            if not full:continue
            ts=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1))].astype(np.int32)
            rec['fine_ticks']=int(ts[-1])
            if ts[-1]>cap*stride:continue
            q=routes_from_joint(graph,st,ts,cfg,1);v={}
            if validate_save(q,graph,d,cfg,1,deadline,output,v):
                r.update(v,selected='dense_joint_seed',solution_fine_ticks=int(ts[-1]),spacing=spacing,elapsed_s=time.perf_counter()-t0)
                if progress:pathlib.Path(progress).write_text(json.dumps(dict(stage='dense_joint_seed',agents=n,attempts=len(r['stage_attempts']))))
                return r
            rec['validation']=v
    r0=v47.solve(file,seed,budget,output,deadline,progress)
    r0.update(mode='v49_portfolio',fallback_selected=r0.get('selected'),selected='v47_fallback',stage_attempts=r['stage_attempts'],spacing=spacing,elapsed_s=time.perf_counter()-t0)
    return r0
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--variants',type=int,default=32);a.add_argument('--spacing',type=float,default=.5);a.add_argument('--stage-budget',type=float,default=1.18);x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.variants,x.spacing,x.stage_budget)),flush=True)
