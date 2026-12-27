"""V44 geometry, terminal bounds and coordinated prefix regression gates."""
import importlib,pathlib,shutil,subprocess,sys,time
from types import SimpleNamespace
import numpy as np
import pytest

@pytest.fixture(scope='module')
def v44(tmp_path_factory):
    src=pathlib.Path(__file__).resolve().parents[1]/'scripts/experimental/v44'
    d=tmp_path_factory.mktemp('v44')
    for p in src.glob('*.py'):shutil.copy2(p,d/p.name)
    for name,out in [('kernel.cpp','kernel.so'),('macro.cpp','libmacro.so')]:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(src/name),'-o',str(d/out)],check=True)
    names=['roadmap_probe','graph','solver','causal','macro','conflicts','hybrid']
    old={n:sys.modules.pop(n,None) for n in names};sys.path.insert(0,str(d))
    try:yield SimpleNamespace(**{n:importlib.import_module(n) for n in names})
    finally:
        sys.path.remove(str(d))
        for n in names:
            sys.modules.pop(n,None)
            if old[n] is not None:sys.modules[n]=old[n]

def cfg():return SimpleNamespace(dt=.01,v_max=1.,a_max=2.,r_agent=.3)
def make_graph(xy,edges):
    xy=np.asarray(xy,float);pairs=np.array([e for a,b,d in edges for e in ((a,b,d),(b,a,d))],np.int32)
    pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
    off=np.r_[0,np.cumsum(np.bincount(pairs[:,0],minlength=len(xy)))].astype(np.int32)
    return xy,off,np.ascontiguousarray(pairs[:,1]),np.ascontiguousarray(pairs[:,2])
def route(v44,xy,ids,ticks):
    ids=np.array(ids,np.int32);ticks=np.array(ticks,np.int32)
    return v44.solver.Route(ids,ticks,v44.solver.expand(xy,ids,ticks,25,cfg()))
def exact_hit(a,b):
    H=max(len(a),len(b));a=a[np.minimum(np.arange(H),len(a)-1)];b=b[np.minimum(np.arange(H),len(b)-1)]
    q=a[:-1]-b[:-1];w=a[1:]-b[1:]-q;ww=np.sum(w*w,axis=1)
    u=np.clip(np.divide(-np.sum(q*w,axis=1),ww,out=np.zeros_like(ww),where=ww>0),0,1)
    return bool(np.any(np.linalg.norm(q+u[:,None]*w,axis=1)<(.6+2*.01**2/4+1e-9)))

@pytest.mark.parametrize('prune',[False,True])
def test_sipp_optimized_crossings(v44,monkeypatch,prune):
    monkeypatch.setenv('V44_TERMINAL_PRUNE','1' if prune else '0')
    gr=make_graph([[1,2],[2,1],[3,2],[2,3]],[(0,2,10),(1,3,10)])
    for delay in range(0,10,2):
        q=route(v44,gr[0],[1,1,3] if delay else [1,3],[0,delay,delay+10] if delay else [0,10])
        p,_,_,_=v44.solver.native_plan(gr,0,2,60,25,{1:q},cfg(),time.perf_counter()+1,sipp=True)
        assert p is not None and not exact_hit(p.samples,q.samples)

def test_terminal_deadline_necessary_bound(v44,monkeypatch):
    gr=make_graph([[1,2],[2,1],[3,2],[2,2.4],[2,2]],[(0,4,6),(4,2,6),(1,3,8)])
    # Goal 3 occupies a cut vertex's neighbourhood at time zero.
    q=route(v44,gr[0],[3],[0])
    monkeypatch.setenv('V44_TERMINAL_PRUNE','1')
    p,st,code,_=v44.solver.native_plan(gr,0,2,40,25,{1:q},cfg(),time.perf_counter()+1,sipp=True)
    assert p is None and code==-1 and st[4]==5
    monkeypatch.setenv('V44_TERMINAL_PRUNE','0')
    p0,_,_,_=v44.solver.native_plan(gr,0,2,40,25,{1:q},cfg(),time.perf_counter()+1,sipp=True)
    assert p0 is None
    # Same terminal occupied later: crossing beforehand remains allowed.
    q=route(v44,gr[0],[1,1,3],[0,18,26])
    for x in ('0','1'):
        monkeypatch.setenv('V44_TERMINAL_PRUNE',x)
        p,_,_,_=v44.solver.native_plan(gr,0,2,40,25,{1:q},cfg(),time.perf_counter()+1,sipp=True)
        assert p is not None and not exact_hit(p.samples,q.samples)

def test_capacity_aware_lanes(v44):
    from src.environment import Environment
    env=Environment.build('Warehouse','v39_reconstruction')
    s=np.array([[1.,2.]]);g=np.array([[29.,18.]])
    gr=v44.graph.enhanced_build(env,s,g,cfg(),.25,.75,'lanes')
    xy=gr[0][2:]
    # Each physical aisle has two robust lanes across its centre strip.
    for center in np.linspace(3.,27.,6):
        x=np.unique(xy[(xy[:,1]>8)&(xy[:,1]<12)&(np.abs(xy[:,0]-center)<=.45+1e-10),0])
        assert len(x)>=2 and x.max()-x.min()>.6
    # Every added edge is actually obstacle-clear (independent geometry).
    from src.validation import _reference_distances
    src=np.repeat(np.arange(len(gr[0])),np.diff(gr[1]));a,b=gr[0][src],gr[0][gr[2]]
    for ob in env.obstacles:assert np.all(_reference_distances(a,b,ob)>=.3-1e-12)

def test_coordinated_macro_prefix(v44):
    from src.environment import Environment
    from src.validation import validate_trajectory
    env=Environment('tiny',5.,5.,[])
    s=np.array([[1.,2.],[2.,1.]]);g=np.array([[3.,2.],[2.,3.]])
    gr=v44.graph.enhanced_build(env,s,g,cfg(),.25,.75,'standard')
    st,_,k=v44.macro.prefix(gr,2,25,7,5,cfg(),0,1.)
    assert k>0 and np.array_equal(st[0],np.arange(2))
    p=v44.solver.pad([v44.solver.expand(gr[0],st[:,i],np.arange(len(st))*7,25,cfg()) for i in range(2)])
    assert not exact_hit(p[0],p[1])
    v=validate_trajectory(p,s,gr[0][st[-1]],env,cfg())
    assert v['geometry_ok'] and v['kinematic_ok'] and v['endpoint_ok']
    assert v44.solver.strict_certificate(p,cfg())['continuous_pair_certificate']

def test_causal_conflict_witness_exact(v44):
    gr=make_graph([[1,2],[2,1],[3,2],[2,3],[4,4]],[(0,2,10),(1,3,10)])
    a=route(v44,gr[0],[0,2],[0,10]);b=route(v44,gr[0],[1,3],[0,10]);c=route(v44,gr[0],[4,4],[0,10])
    assert v44.causal.exact_conflicts(a,{1:b,2:c},cfg(),25)==[1]
