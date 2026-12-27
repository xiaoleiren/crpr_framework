import pathlib,sys,time
import numpy as np
HERE=pathlib.Path(__file__).parent
sys.path.insert(0,str(HERE.parent/'v44'))
from solver import expand,CRPRConfig,_load_config
from schedule_core import schedule,forbidden_masks
cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
def run(xy,paths,cap=100,hints=None,fixed=()):
    if hints is None:hints=[None]*len(paths)
    return schedule(np.array(xy,float),[np.array(p,np.int32) for p in paths],hints,cfg,25,cap,time.perf_counter()+5,expand,fixed)
def test_crossing():
    r,m=run([[0,1],[2,1],[1,0],[1,2]],[[0,1],[2,3]])
    assert r is not None,m
    a,b=[expand(np.array([[0,1],[2,1],[1,0],[1,2]],float),ids,ts,25,cfg) for ids,ts in r]
    n=max(len(a),len(b));d=a[np.minimum(np.arange(n),len(a)-1)]-b[np.minimum(np.arange(n),len(b)-1)]
    assert np.min(np.linalg.norm(d,axis=1))>.6
def test_swap_without_refuge():
    r,m=run([[0,0],[2,0]],[[0,1],[1,0]])
    assert r is None and m['status']=='INFEASIBLE',m
def test_swap_with_refuge():
    r,m=run([[0,0],[2,0],[1,1]],[[0,2,1],[1,0]])
    assert r is not None,m
def test_permanent_block():
    r,m=run([[0,0],[2,0],[1,0],[1,1]],[[0,1],[3,2]],hints=[None,np.array([0])],fixed=[1])
    assert r is None,m
def test_convoy():
    r,m=run([[0,0],[2,0],[1,0],[3,0]],[[0,1],[2,3]])
    assert r is not None,m

def test_unsat_core():
    # Irrelevant third robot must not be required in the certificate.
    from schedule_core import schedule
    xy=np.array([[0,0],[2,0],[0,3],[2,3]],float)
    paths=[np.array(q,np.int32) for q in [[0,1],[1,0],[2,3]]]
    r,m=schedule(xy,paths,[None]*3,cfg,25,100,time.perf_counter()+5,expand,cores=True)
    assert r is None and m['status']=='INFEASIBLE' and set(m['core'])=={0,1},m

def test_offset_kernel_against_chord():
    rng=np.random.default_rng(123)
    for _ in range(32):
        a=rng.uniform(0,3,(4,2));d=np.array([12,13],np.int32)
        samples=[expand(a,np.array([0,1]),np.array([0,12]),25,cfg),expand(a,np.array([2,3]),np.array([0,13]),25,cfg)]
        diam=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
        mask,m=forbidden_masks(samples,d,[(0,1)],25,diam)
        for delta in range(-13,13):
            shift=delta*25;lo=max(0,shift);hi=min(12*25,13*25+shift)
            z=samples[0][lo:hi+1]-samples[1][lo-shift:hi-shift+1]
            if len(z)==1:expected=np.linalg.norm(z[0])<=diam
            else:
                v=np.diff(z,axis=0);vv=np.sum(v*v,axis=1)
                t=np.clip(np.divide(-np.sum(z[:-1]*v,axis=1),vv,out=np.zeros(len(v)),where=vv>0),0,1)
                expected=np.any(np.linalg.norm(z[:-1]+v*t[:,None],axis=1)<=diam)
            assert bool(mask[0,delta+m])==expected

def test_reverse_reservation_latest_departure():
    from reverse_time import reverse_graph,reverse_plan
    from solver import Route
    # Agent 0 crosses perpendicular to a fixed early-moving agent 1.
    xy=np.array([[0,1],[1,0],[2,1],[1,2]],float)
    # Each agent has its own direct directed pair.
    graph=(xy,np.array([0,1,2,3,4],np.int32),np.array([2,3,0,1],np.int32),np.array([10,10,10,10],np.int32))
    rg,perm=reverse_graph(graph,2);cap=40
    p=Route(np.array([1,3],np.int32),np.array([0,10],np.int32),expand(xy,[1,3],[0,10],25,cfg))
    q,*_=reverse_plan(graph,rg,perm,0,2,cap,25,{1:p},cfg,time.perf_counter()+3)
    assert q is not None and q.ids[0]==0 and q.ids[-1]==2 and q.ticks[-1]<=cap
    assert q.ids[1]==0 and q.ticks[1]>0
    N=max(len(q.samples),len(p.samples))
    z=q.samples[np.minimum(np.arange(N),len(q.samples)-1)]-p.samples[np.minimum(np.arange(N),len(p.samples)-1)]
    assert np.linalg.norm(z,axis=1).min()>=.6

def test_route_pool_keeps_alternatives():
    from pool_solver import Pool
    from solver import Route
    xy=np.array([[0,1],[2,1],[1,0],[1,2]],float)
    def make(ids,ts):return Route(np.array(ids,np.int32),np.array(ts,np.int32),expand(xy,ids,ts,25,cfg))
    p=Pool(2,cfg,25)
    a=p.add(0,make([0,1],[0,10]));b=p.add(1,make([2,3],[0,10]))
    c=p.add(1,make([2,2,3],[0,12,22]))
    assert b in p.adj[a] and c not in p.adj[a]
    selected,log=p.select(1,{0:a},0)
    assert selected=={0:a,1:c} and log['selected']==2
