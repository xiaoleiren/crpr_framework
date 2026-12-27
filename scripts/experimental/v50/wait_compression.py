"""Quality-stage experiment: remove explicit waiting, not movement time.
A strict incumbent is the starting point. All spatial segments, analytic
rest-to-rest motion durations and the original horizon remain unchanged.
Changes are transactional, screened against the full continuous pair
certificate (including permanent goals). This is an offline diagnostic;
no new feasibility claim is inferred from its extra computation budget.
"""
from __future__ import annotations
import pathlib,sys,time,json,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v49'))
from pool_solver import Pool,Route,expand,CRPRConfig,_load_config,load_instance,environment_from_instance,validate_save
from window_quality import load_routes
from audit_horizon import independent_audit

def waits(q):
    return [(int(q.ticks[k+1]-q.ticks[k]),int(k)) for k in np.flatnonzero(q.ids[:-1]==q.ids[1:]) if q.ticks[k+1]>q.ticks[k]]

def advance_wait(q,k,delta,xy,stride,cfg):
    """Remove delta ticks of stationary wait and advance the entire suffix."""
    assert q.ids[k]==q.ids[k+1] and 0<delta<=q.ticks[k+1]-q.ticks[k]
    ids=q.ids.copy();ts=q.ticks.copy();ts[k+1:]-=delta
    if ts[k+1]==ts[k]:ids=np.delete(ids,k+1);ts=np.delete(ts,k+1)
    if len(ids)<2 or np.any(np.diff(ts)<=0):return None
    return Route(ids.astype(np.int32),ts.astype(np.int32),expand(xy,ids,ts,stride,cfg))

def metrics(routes,stride,cfg):
    ts=[int(q.ticks[-1]) for q in routes.values()]
    return {'last_primitive_s':max(ts)*stride*cfg.dt,'total_arrival_s':sum(ts)*stride*cfg.dt,
            'explicit_wait_s':sum(d for q in routes.values() for d,k in waits(q))*stride*cfg.dt}

def compress(routes,xy,stride,cfg,deadline,max_trials=500,joint=True):
    routes=routes.copy();pool=Pool(len(routes),cfg,stride);events=[];trials=0
    before=metrics(routes,stride,cfg)
    def conflicts(i,q,ignored=()):
        blocked=[]
        for j,r in routes.items():
            if time.perf_counter()>=deadline:return None
            if j!=i and j not in ignored and pool.conflict(q,r):blocked.append(j)
        return blocked
    for _ in range(3):
        changed=False
        for i in sorted(routes,key=lambda i:(-routes[i].ticks[-1],i)):
            if trials>=max_trials or time.perf_counter()>=deadline:break
            # More recent wait positions remain valid until this robot changes;
            # recommence the next pass rather than use a stale index.
            for d,k in sorted(waits(routes[i]),reverse=True):
                accepted=False
                for delta in dict.fromkeys((d,max(1,d//2),1)):
                    if trials>=max_trials or time.perf_counter()>=deadline:break
                    q=advance_wait(routes[i],k,delta,xy,stride,cfg);trials+=1
                    if q is None:continue
                    hit=conflicts(i,q)
                    if hit is None:break
                    if not hit:
                        routes[i]=q;events.append({'agents':[int(i)],'removed_ticks':[delta]});accepted=True;changed=True;break
                    if not joint or len(hit)!=1:continue
                    j=hit[0]
                    # One blocker may safely advance by the same delta. Only
                    # waits no later than the moved primitive are considered.
                    for jd,jk in sorted(waits(routes[j]),reverse=True)[:3]:
                        if jd<delta or trials>=max_trials or time.perf_counter()>=deadline:continue
                        other=advance_wait(routes[j],jk,delta,xy,stride,cfg);trials+=1
                        if other is None or pool.conflict(q,other):continue
                        # q already tested vs every unchanged route; other
                        # must also be collision-free against all unchanged.
                        h=conflicts(j,other,(i,))
                        if h is None or h:continue
                        routes[i]=q;routes[j]=other
                        events.append({'agents':[int(i),int(j)],'removed_ticks':[delta,delta]});accepted=True;changed=True;break
                    if accepted:break
                if accepted:break
        if not changed:break
    return routes,dict(before=before,after=metrics(routes,stride,cfg),trials=trials,accepted=len(events),joint_commits=sum(len(x['agents'])==2 for x in events),events=events)

def run(instance,trajectory,output,budget=5.,joint=True):
    # Parent re-audit is outside the quality-search diagnostic budget.
    parent=independent_audit(instance,trajectory)
    if not parent['strict_audit_pass']:raise ValueError('parent failed strict audit')
    t=time.perf_counter();deadline=t+budget;d=load_instance(instance);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    with np.load(trajectory,allow_pickle=False) as z:xy,stride,routes=load_routes(z)
    out,summary=compress(routes,xy,stride,cfg,deadline-.85,joint=joint)
    r={'instance':pathlib.Path(instance).stem,'parent':pathlib.Path(trajectory).name,'parent_audit':parent,'quality':summary,'strict_success':False,'mode':'joint' if joint else 'single'}
    validate_save(out,(xy,),d,cfg,stride,deadline,output,r)
    r['external_audit']=independent_audit(instance,output) if r['strict_success'] else None
    r['quality_elapsed_s']=time.perf_counter()-t
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('trajectory');p.add_argument('output');p.add_argument('--budget',type=float,default=5.);p.add_argument('--single',action='store_true');a=p.parse_args()
    print(json.dumps(run(a.instance,a.trajectory,a.output,a.budget,not a.single)),flush=True)
