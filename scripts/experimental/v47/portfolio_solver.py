"""V47 experimental candidate: V46 cheap joint stage, async event stage,
reservation fallback, then deadline-aware incumbent-preserving quality.
All stages share a single absolute wall-clock deadline.
"""
from __future__ import annotations
import sys,pathlib,time,math,json,argparse,os,tempfile
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
from event_solver import (plan as event_plan,gate_geometry,validate_save,enhanced_build,CRPRConfig,_load_config,
    load_instance,environment_from_instance,pad,compute_makespan,sum_of_costs)
sys.path.insert(0,str(HERE.parent/'v46'))
from horizon_solver import plan_graph,minimum_ticks,routes_from_joint
from solver import solve as reservation_solve
from replan_quality import optimize_replan
from window_quality import load_routes

def solve(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,quality=True,asynchronous=True):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline is not None else t0+budget
    os.environ['V44_TERMINAL_PRUNE']='0'
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    stride=round(.25/cfg.dt);bs=stride*cfg.dt;cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
    graph=enhanced_build(env,s,g,cfg,bs,.75,'lanes');gates=gate_geometry(env,cfg.r_agent)
    events=[];selected=None;routes=None;source_stride=None;r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],strict_success=False,status='failed')
    # Preserve V46 first-stage configuration. Same four internal seeds,
    # same 0.38 s cap. Inside the original horizon only.
    stage_end=min(t0+.38,deadline-1.2)
    for j in range(4):
        if time.perf_counter()>=stage_end-.01:break
        st,t,stats,rc=plan_graph(graph,n,cfg,stride,9,cap*2,seed+j,min(.12,stage_end-time.perf_counter()),1,0)
        complete=len(st)>1 and np.array_equal(st[-1],np.arange(n)+n)
        e=dict(stage='sync',seed=seed+j,complete=bool(complete),simultaneous_goals=int(np.sum(st[-1]==np.arange(n)+n)) if len(st) else 0,native_code=rc);events.append(e)
        if not complete:continue
        ts=np.r_[0,np.cumsum(minimum_ticks(graph[0][st[:-1]],graph[0][st[1:]],cfg,1).max(1))].astype(np.int32)
        e['fine_ticks']=int(ts[-1])
        if ts[-1]>cap*stride:continue
        q=routes_from_joint(graph,st,ts,cfg,1);v={}
        if validate_save(q,graph,d,cfg,1,deadline,output,v):
            r.update(v);routes=q;source_stride=1;selected='joint_compressed';break
        e['validation']=v
    # Development evidence: the event planner complemented V46 in
    # environments without one-lane wall cuts. Do not expend remaining
    # time on the failed Narrow-specific heuristic by default.
    if selected is None and asynchronous and not len(gates):
        stage_end=min(time.perf_counter()+.68,deadline-1.25)
        for j in range(3):
            left=stage_end-time.perf_counter()
            if left<.025:break
            q,stats,rc=event_plan(graph,n,cfg,stride,cap,seed+j,min(.24,left),0,gates)
            events.append(dict(stage='async',seed=seed+j,rc=rc,stats=stats))
            if rc!=1:continue
            v={}
            if validate_save(q,graph,d,cfg,stride,deadline,output,v):
                r.update(v);routes=q;source_stride=stride;selected='asynchronous';break
    if selected is None:
        narrow=str(d['env_name']).lower().startswith('narrow')
        r=reservation_solve(pathlib.Path(file),seed,budget,'cut' if narrow else 'bottleneck',False,0,True,0,output,'lanes',True,deadline,progress,True,narrow)
        selected='reservation_fallback'
        if r.get('strict_success') and output and pathlib.Path(output).exists():
            with np.load(output,allow_pickle=False) as z:
                xy,source_stride,routes=load_routes(z)
            if not np.array_equal(xy,graph[0]):routes=None
    r.update(mode='v47_portfolio',selected=selected,seed_results=events,num_gates=len(gates),seed=seed,cap_ticks=cap,
        first_solution_s=time.perf_counter()-t0 if r.get('strict_success') else None,quality_enabled=quality,async_enabled=asynchronous)
    # Do not risk a certified incumbent when validation time is short.
    # The optimizer is conventional fixed-reservation improvement, not
    # the event-search novelty. No extra five-second budget.
    reserve=1.45 if n>=80 else .85
    if quality and r.get('strict_success') and routes is not None and time.perf_counter()<deadline-reserve-.12:
        initial=dict(soc_m=r['soc_m'],makespan_s=r['makespan_s'])
        q,m=optimize_replan(routes,graph,cfg,source_stride,min(time.perf_counter()+.85,deadline-reserve),40,seed,'excess')
        r['quality_initial']=initial;r['quality_optimization']=m
        if m['accepted'] and time.perf_counter()<deadline-reserve+.02:
            p=pad([q[i].samples for i in range(n)])
            length=sum_of_costs(p);makespan=compute_makespan(p,g,cfg.dt)
            if length<=initial['soc_m']+1e-7 and makespan<=initial['makespan_s']+1e-7 and (length<initial['soc_m']-1e-7 or makespan<initial['makespan_s']-1e-7):
                tmp=str(pathlib.Path(output).with_name(pathlib.Path(output).stem+'.quality.npz')) if output else None
                v={}
                if validate_save(q,graph,d,cfg,1,deadline,tmp,v):
                    if tmp:os.replace(tmp,output)
                    r.update(v);r['quality_committed']=True
                else:r['quality_rejected_validation']=v
    r['elapsed_s']=time.perf_counter()-t0;return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--no-quality',action='store_true');a.add_argument('--no-async',action='store_true');x=a.parse_args()
    print(json.dumps(solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,not x.no_quality,not x.no_async)),flush=True)
