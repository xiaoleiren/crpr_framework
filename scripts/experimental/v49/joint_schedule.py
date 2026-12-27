"""Retiming joint safe spatial seed by simultaneous event constraint search.
V46 sequential retiming is deliberately replaced by all-agent scheduling."""
from schedule_solver import *
from schedule_solver import _load_config
from resources import clearance
sys.path.insert(0,str(HERE.parent/'v46'))
from horizon_solver import plan_graph,minimum_ticks,enhanced_build
def solve_joint(file,seed=0,budget=5.,output=None,absolute_deadline=None,progress=None,tries=4,merge=4,angle=.3):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs);graph=enhanced_build(env,s,g,cfg,bs,.75,'lanes');xy=graph[0]
    cutoff=deadline-(1.10 if n>=80 else .70)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='joint_seed_schedule',strict_success=False,status='failed',cap_ticks=cap,attempts=[])
    for k in range(tries):
        if time.perf_counter()>cutoff-.21:break
        states,ticks,stats,rc=plan_graph(graph,n,cfg,stride,9,cap*2,seed+k,min(.24,cutoff-time.perf_counter()),1,0)
        rec=dict(seed=seed+k,code=rc,joint_goals=int(np.sum(states[-1]==np.arange(n)+n)) if len(states) else 0)
        r['attempts'].append(rec)
        if len(states)<2 or not np.array_equal(states[-1],np.arange(n)+n):continue
        steps=minimum_ticks(xy[states[:-1]],xy[states[1:]],cfg,stride).max(1)
        ts=np.r_[0,np.cumsum(steps)]
        rec['compressed_seed_ticks']=int(ts[-1])
        paths=[];hints=[]
        for i in range(n):
            ids=states[:,i];moving=np.flatnonzero(ids[1:]!=ids[:-1])
            path=np.r_[ids[0],ids[moving+1]];hh=ts[moving]
            # Preserve the initial joint traffic route but reduce stop
            # count: shortcut only legal chords with limited lateral deviation.
            pp=[int(path[0])];newhint=[];j=0
            while j<len(path)-1:
                ks=np.arange(j+1,min(len(path),j+1+merge))
                p0=xy[path[j]];p1=xy[path[ks]]
                legal=clearance(np.repeat(p0[None],len(ks),axis=0),p1,env,cfg.r_agent)
                for m,l in reversed(list(zip(ks,legal))):
                    if not l:continue
                    v=p1[m-j-1]-p0;ll=np.linalg.norm(v)
                    if ll<1e-10:continue
                    z=xy[path[j:m+1]]-p0
                    lateral=np.linalg.norm(z-np.clip(z@v/(ll*ll),0,1)[:,None]*v,axis=1).max(initial=0)
                    if lateral<=angle or m==j+1:break
                pp.append(int(path[m]));newhint.append(int(hh[j]));j=int(m)
            paths.append(np.array(pp,np.int32))
            hints.append(np.rint(np.array(newhint)*min(1,cap/ts[-1])).astype(int))
        result,st=schedule(xy,paths,hints,cfg,stride,cap,min(cutoff,time.perf_counter()+max(.25,(cutoff-time.perf_counter())/(tries-k))),expand,(),seed+k,False)
        rec['schedule']=st
        if progress:pathlib.Path(progress).write_text(json.dumps(r))
        if result is not None:
            sol={i:Route(ids,ts,expand(xy,ids,ts,stride,cfg)) for i,(ids,ts) in enumerate(result)}
            r['solution_ticks']=max(int(q.ticks[-1]) for q in sol.values())
            if r['solution_ticks']<=cap:validate_save(sol,graph,d,cfg,stride,deadline,output,r)
            if r['strict_success']:break
    r['elapsed_s']=time.perf_counter()-t0;return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--progress');a.add_argument('--tries',type=int,default=4);a.add_argument('--merge',type=int,default=4);a.add_argument('--angle',type=float,default=.3);x=a.parse_args()
    print(json.dumps(solve_joint(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,x.tries,x.merge,x.angle)),flush=True)
