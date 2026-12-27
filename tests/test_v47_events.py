"""Unit gates: asynchronous primitive coordination and transactional edits."""
import pathlib,subprocess,sys,shutil,importlib,time
from types import SimpleNamespace
import numpy as np
import pytest
@pytest.fixture(scope='module')
def v47(tmp_path_factory):
    root=pathlib.Path(__file__).resolve().parents[1]/'scripts/experimental'
    d=tmp_path_factory.mktemp('v47')
    for v in ('v44','v47'):
        (d/v).mkdir()
        for p in (root/v).glob('*'):
            if p.suffix in ('.py','.cpp'):shutil.copy2(p,d/v/p.name)
    for v,src,so in [('v44','kernel.cpp','kernel.so'),('v47','events.cpp','events.so')]:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(d/v/src),'-o',str(d/v/so)],check=True)
    names=['roadmap_probe','graph','solver','event_solver','window_quality','replan_quality']
    old={n:sys.modules.pop(n,None) for n in names};oldpath=sys.path.copy();sys.path.insert(0,str(d/'v47'))
    try:yield SimpleNamespace(**{n:importlib.import_module(n) for n in names[3:]})
    finally:
        sys.path[:]=oldpath
        for n in names:
            sys.modules.pop(n,None)
            if old[n] is not None:sys.modules[n]=old[n]

def cfg():return SimpleNamespace(dt=.01,v_max=1.,a_max=2.,r_agent=.3)
def graph(xy,edges):
    xy=np.asarray(xy,float);p=np.asarray([x for i,j,d in edges for x in [(i,j,d),(j,i,d)]],np.int32)
    p=p[np.lexsort((p[:,1],p[:,0]))];off=np.r_[0,np.cumsum(np.bincount(p[:,0],minlength=len(xy)))].astype(np.int32)
    return xy,off,np.ascontiguousarray(p[:,1]),np.ascontiguousarray(p[:,2])

def test_async_nonuniform_actions(v47):
    # Independent movements of different durations; the short action
    # completes before the long action, unlike a shared coarse slot.
    gr=graph([[1,1],[1,4],[2,1],[4,4]],[(0,2,6),(1,3,14)])
    m=v47.event_solver
    routes,st,rc=m.plan(gr,2,cfg(),25,30,0,1.,0,np.empty((0,4)))
    assert rc==1 and st['found']
    assert routes[0].ticks[-1]==6 and routes[1].ticks[-1]==14
    assert m.strict_certificate(m.pad([routes[i].samples for i in range(2)]),cfg())['continuous_pair_certificate']

def test_async_crossing_with_stationary_tail(v47):
    # Intersecting edges with different motion lengths. Simultaneous
    # departure is unsafe. Later event must wait for active motion or
    # choose a safe relative offset; the independent certificate decides.
    gr=graph([[1,2],[2,1],[4,2],[2,3]],[(0,2,14),(1,3,10)])
    m=v47.event_solver;routes,st,rc=m.plan(gr,2,cfg(),25,35,0,1.,0,np.empty((0,4)))
    assert rc==1 and st['found']
    assert any(len(r.ids)>2 for r in routes.values())
    assert m.strict_certificate(m.pad([routes[i].samples for i in range(2)]),cfg())['continuous_pair_certificate']

def test_gate_capacity_detection(v47):
    from src.geometry import Rectangle
    m=v47.event_solver
    a=SimpleNamespace(obstacles=[Rectangle(2,0,3,1),Rectangle(2,2.2,3,4)])
    b=SimpleNamespace(obstacles=[Rectangle(2,0,3,1),Rectangle(2,2.5,3,4)])
    ga=m.gate_geometry(a,.3);gb=m.gate_geometry(b,.3)
    assert ga.shape==(1,4) and ga[0,0]==0 and ga[0,1]==2.5
    assert len(gb)==0

def test_time_window_shortcut_preserves_anchors(v47):
    m=v47.window_quality;xy=np.array([[1.,1.],[1.,2.],[2.,2.],[4.,2.]])
    ids=np.array([0,1,2,3],np.int32);ticks=np.array([0,6,12,22],np.int32)
    r=m.Route(ids,ticks,m.expand(xy,ids,ticks,25,cfg()))
    env=SimpleNamespace(obstacles=[])
    c=m.make_candidate(r,xy,cfg(),25,env,0,2)
    assert c is not None
    q,start,end=c
    assert start==0 and end==300 and q.ticks[-1]==22
    np.testing.assert_allclose(q.samples[300:],r.samples[300:])
    assert len(q.ids)<len(r.ids)

def test_suffix_goal_hold_is_not_ignored(v47):
    m=v47.window_quality
    # A arrives earlier at the crossing, then holds at its goal; B passes
    # that point later. Checking only the candidate prefix would miss it.
    xy=np.array([[1.,2.],[2.,2.],[2.,1.],[2.,3.]])
    a=m.Route(np.array([0,1]),np.array([0,6]),m.expand(xy,np.array([0,1]),np.array([0,6]),25,cfg()))
    b=m.Route(np.array([2,2,3]),np.array([0,12,22]),m.expand(xy,np.array([2,2,3]),np.array([0,12,22]),25,cfg()))
    assert m.collide(a,b,cfg(),0,None)
    assert not m.collide(a,b,cfg(),0,150)
