"""Infeasible robot-core guided spatial and temporal repair. The CP core is
sufficient for the route model, never a physical no-solution certificate."""
from schedule_solver import *
from schedule_solver import _load_config
def repair(file,seed=0,budget=5.,output=None,absolute_deadline=None,partial=None,progress=None,iterations=30,initial_lock=5):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d=load_instance(file);s,g=d['starts'],d['goals'];n=len(s);env=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=cfg.dt*stride
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        if not np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12):raise ValueError('instance/config mismatch')
    cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs);graph,gates,macro=express_graph(env,s,g,cfg,bs);xy,off,nb,du=graph
    src=np.repeat(np.arange(len(xy)),np.diff(off));a=xy[src];b=xy[nb];v=b-a;w=xy[None,:2*n]-a[:,None];vv=np.sum(v*v,axis=1)
    u=np.clip(np.divide(np.sum(w*v[:,None,:],axis=2),vv[:,None],out=np.zeros((len(a),2*n)),where=vv[:,None]>0),0,1)
    dist=np.linalg.norm(w-u[...,None]*v[:,None,:],axis=2);hit=np.maximum(0,1-dist/(2*cfg.r_agent+.04)).reshape(len(a),2,n).sum(1);total=hit.sum(1)
    base=12*(total[None]-hit.T)
    paths=[shortest(graph,i,n,base) for i in range(n)];hints=[None]*n;fixed=set();routes={};orig={};owners=[]
    if partial:
        with np.load(partial) as p:
            assert str(p['instance_hash'])==str(d['instance_hash']) and np.array_equal(xy,p['nodes'])
            owners=p['owners'].tolist()
            for k,i in enumerate(owners):
                a,b=p['offsets'][k:k+2];ii,tt=p['ids'][a:b],p['ticks'][a:b]
                paths[i],hints[i]=decode(ii,tt);routes[i]=Route(ii,tt,expand(xy,ii,tt,stride,cfg))
        fixed=set(owners)
    missing=sorted(set(range(n))-set(owners));rng=np.random.default_rng(seed)
    cutoff=deadline-(1.10 if n>=80 else .70)
    def reroute_native(i):
        p,*_=native_plan(graph,i,n,cap,stride,{j:routes[j] for j in sorted(fixed) if j!=i},cfg,min(cutoff,time.perf_counter()+.16),sipp=True)
        if p is not None:paths[i],hints[i]=decode(p.ids,p.ticks);return True
        return False
    if partial and initial_lock:
        votes=np.zeros(len(owners))
        for i in missing:
            p,st,rc,votes_i=native_plan(graph,i,n,cap,stride,routes,cfg,min(cutoff,time.perf_counter()+.12),sipp=True)
            votes+=votes_i
        fixed-=set(owners[j] for j in np.argsort(-votes,kind='stable')[:initial_lock])
        for i in missing:reroute_native(i)
    r=dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],seed=seed,mode='core_repair',strict_success=False,status='failed',cap_ticks=cap,seed_agents=len(owners),missing=missing,iterations=[])
    edge_pen=np.zeros((n,len(du)));visits=np.zeros(n,int)
    for k in range(iterations):
        if time.perf_counter()>cutoff-.18:break
        # bounded solve allows further spatial repairs on UNKNOWN.
        result,stats=schedule(xy,paths,hints,cfg,stride,cap,min(cutoff,time.perf_counter()+1.1),expand,sorted(fixed),seed+k,True)
        r['iterations'].append(stats)
        if progress:pathlib.Path(progress).write_text(json.dumps(r))
        if result is not None:
            sol={i:Route(ids,ts,expand(xy,ids,ts,stride,cfg)) for i,(ids,ts) in enumerate(result)}
            r['solution_ticks']=max(int(q.ticks[-1]) for q in sol.values())
            if r['solution_ticks']<=cap:validate_save(sol,graph,d,cfg,stride,deadline,output,r)
            break
        core=stats.get('core',[])
        if not core:
            if stats['status']=='route_exceeds_horizon':core=[stats['agent']]
            elif missing:core=missing
            else:break
        new=set(core)&fixed
        if new:
            fixed-=new
            # Missing robot can exploit unlocked route space.
            for i in missing:reroute_native(i)
            stats['newly_unlocked']=sorted(new)
            continue
        # Reroute the least previously mutated agent from the actual core.
        # Gradually penalize its previously used edges and disputed terminal
        # intersections. Do not reduce the collision radius or time horizon.
        i=min(core,key=lambda j:(visits[j],j not in missing,j))
        visits[i]+=1;old=paths[i]
        pset=set(zip(old[:-1],old[1:]))
        edge_pen[i]+=np.array([(x,y) in pset or (y,x) in pset for x,y in zip(src,nb)],float)*5
        costs=base.copy();others=[j for j in core if j!=i]
        costs[i]+=edge_pen[i]+(20*hit[:,others].sum(1) if others else 0)+rng.uniform(0,3,len(du))
        paths[i]=shortest(graph,i,n,costs);hints[i]=None
        stats['rerouted']=i;stats['changed']=not np.array_equal(old,paths[i])
    r['elapsed_s']=time.perf_counter()-t0
    return r
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.);a.add_argument('--output');a.add_argument('--absolute-deadline',type=float);a.add_argument('--partial');a.add_argument('--progress');a.add_argument('--iterations',type=int,default=30);a.add_argument('--initial-lock',type=int,default=5);x=a.parse_args()
    print(json.dumps(repair(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.partial,x.progress,x.iterations,x.initial_lock)),flush=True)
