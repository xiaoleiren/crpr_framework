"""Targeted checks for isolated V44 diagnostic code, not a release gate."""
import importlib, pathlib, shutil, subprocess, sys, time
import numpy as np
import pytest
from types import SimpleNamespace

@pytest.fixture(scope='module')
def candidate(tmp_path_factory):
    src=pathlib.Path(__file__).resolve().parents[1]/'scripts/experimental/v44_tail'
    d=tmp_path_factory.mktemp('v44_tail')
    for p in src.glob('*.py'):shutil.copy2(p,d/p.name)
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(src/'kernel.cpp'),'-o',str(d/'kernel.so')],check=True)
    names=['roadmap_probe','graph','solver','bundle_analysis','spatial_donor']
    old={n:sys.modules.pop(n,None) for n in names};sys.path.insert(0,str(d))
    try:yield SimpleNamespace(**{n:importlib.import_module(n) for n in names})
    finally:
        sys.path.remove(str(d))
        for n in names:
            sys.modules.pop(n,None)
            if old[n] is not None:sys.modules[n]=old[n]

def config():return SimpleNamespace(dt=.01,v_max=1.,a_max=2.,r_agent=.3)
def graph():
    return np.array([[1.,2.],[2.,1.],[3.,2.],[2.,3.]]),np.array([0,1,2,3,4],np.int32),np.array([2,3,0,1],np.int32),np.array([10]*4,np.int32)
def route(c,xy,ids,ticks):
    ids=np.array(ids,np.int32);ticks=np.array(ticks,np.int32)
    return c.solver.Route(ids,ticks,c.solver.expand(xy,ids,ticks,25,config()))
@pytest.mark.parametrize('delay',range(12))
def test_crossing_stationary_tail(candidate,delay):
    c=candidate;gr=graph()
    r=route(c,gr[0],[1,1,3],[0,delay+1,delay+11])
    p,_,_,_=c.solver.native_plan(gr,0,2,300,25,{1:r},config(),time.perf_counter()+2,sipp=True)
    assert p is not None
    assert c.solver.strict_certificate(c.solver.pad([p.samples,r.samples]),config())['continuous_pair_certificate']
def test_permanent_obstruction(candidate):
    c=candidate;gr=graph()
    r=c.solver.Route(np.array([1],np.int32),np.array([0],np.int32),np.array([[2.,2.]]))
    p,_,code,_=c.solver.native_plan(gr,0,2,500,25,{1:r},config(),time.perf_counter()+2,sipp=True)
    assert p is None and code==-1
def test_expiring_obstruction(candidate):
    c=candidate;gr=graph()
    p,_,_,_=c.solver.native_plan(gr,0,2,300,25,{},config(),time.perf_counter()+2,ghosts=np.array([[2.,2.]]),guard=20,sipp=True)
    assert p is not None and p.ticks[-1]>20
def test_release_after_tail(candidate):
    c=candidate;gr=graph()
    r=route(c,gr[0],[1,3],[0,10])
    p,_,_,_=c.solver.native_plan(gr,0,2,300,25,{1:r},config(),time.perf_counter()+2,release=100,sipp=True)
    assert p is not None and p.ticks[-1]>=100
    assert c.solver.strict_certificate(c.solver.pad([p.samples,r.samples]),config())['continuous_pair_certificate']
def test_outgoing_closure_random(candidate):
    rng=np.random.default_rng(21)
    for n in range(2,25):
        d=rng.random((n,n))<.17;np.fill_diagonal(d,False)
        groups=candidate.bundle_analysis.component_schedule(d)
        switched=np.zeros(n,bool)
        for g in groups:
            assert not switched[g].any();switched[g]=True
            assert not d[np.ix_(switched,~switched)].any()
        assert switched.all()
def test_real_crossing_guide_closure(candidate):
    c=candidate;xy=graph()[0]
    A=[route(c,xy,[0,2],[0,10]).samples,route(c,xy,[1,1,3],[0,10,20]).samples]
    B=[route(c,xy,[0,0,2],[0,10,20]).samples,route(c,xy,[1,3],[0,10]).samples]
    q=c.bundle_analysis.inspect(A,B,config())
    assert q['blocked_single_swaps']==2 and q['component_sizes']==[2] and q['all_prefixes_certified']
