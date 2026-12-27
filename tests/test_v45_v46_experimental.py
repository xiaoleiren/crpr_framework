"""V45/V46 research prototype gates: joint-state geometry and event repair."""
import pathlib,subprocess,sys,shutil,importlib,time
from types import SimpleNamespace
import numpy as np
import pytest
@pytest.fixture(scope='module')
def v46(tmp_path_factory):
    root=pathlib.Path(__file__).resolve().parents[1]/'scripts/experimental'
    d=tmp_path_factory.mktemp('v46')
    for v in ('v44','v45','v46'):
        (d/v).mkdir()
        for p in (root/v).glob('*'):
            if p.suffix in ('.py','.cpp'):shutil.copy2(p,d/v/p.name)
    for v,src,so in [('v44','kernel.cpp','kernel.so'),('v45','joint.cpp','joint.so'),('v46','local_joint.cpp','local_joint.so'),('v46','adaptive.cpp','adaptive.so'),('v46','transaction.cpp','transaction.so')]:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(d/v/src),'-o',str(d/v/so)],check=True)
    names=['roadmap_probe','graph','solver','warmstart','joint_solver','local_solver','horizon_solver','fine_solver','adaptive_solver','transaction_solver','portfolio_solver']
    old={n:sys.modules.pop(n,None) for n in names};oldpath=sys.path.copy();sys.path.insert(0,str(d/'v46'));sys.path.insert(0,str(d/'v45'))
    try:yield SimpleNamespace(**{n:importlib.import_module(n) for n in ('local_solver','joint_solver','horizon_solver','fine_solver','adaptive_solver','transaction_solver','portfolio_solver')})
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

def test_joint_opposed_swap_with_refuge(v46):
    # Start and goal indices are distinct even when their coordinates match.
    gr=graph([[1,2],[3,2],[3,2],[1,2],[2,2],[2,3]],[(0,4,6),(1,4,6),(2,4,6),(3,4,6),(4,5,6),(0,3,1),(1,2,1)])
    m=v46.joint_solver
    st,t,stats,rc=m.plan_graph(gr,2,cfg(),25,6,80,0,1.,32,1)
    assert stats['found'] and np.array_equal(st[-1],[2,3])
    paths=m.pad([m.expand(gr[0],st[:,i],t,25,cfg()) for i in range(2)])
    assert m.strict_certificate(paths,cfg())['continuous_pair_certificate']
    assert np.any(st==5), 'requires temporary refuge'

def test_local_dynamic_crossing(v46):
    gr=graph([[1,2],[2,1],[3,2],[2,3]],[(0,2,10),(1,3,10)])
    m=v46.local_solver
    q=m.Route(np.array([1,3],np.int32),np.array([0,10],np.int32),m.expand(gr[0],np.array([1,3]),np.array([0,10]),25,cfg()))
    p,stats=m.local_plan(gr,[0],2,{1:q},cfg(),25,10,60,0,1.,24,1)
    assert p is not None and stats['found']
    assert m.strict_certificate(m.pad([p[0].samples,q.samples]),cfg())['continuous_pair_certificate']

def test_local_goal_hold_after_future_crossing(v46):
    gr=graph([[1,2],[2,1],[2,2],[2,3]],[(0,2,6),(1,3,10)])
    m=v46.local_solver
    q=m.Route(np.array([1,1,3],np.int32),np.array([0,16,26],np.int32),m.expand(gr[0],np.array([1,1,3]),np.array([0,16,26]),25,cfg()))
    p,stats=m.local_plan(gr,[0],2,{1:q},cfg(),25,8,80,0,1.,32,1)
    assert p is not None and stats['found']
    assert p[0].ticks[-1]>16
    assert m.strict_certificate(m.pad([p[0].samples,q.samples]),cfg())['continuous_pair_certificate']

def test_uniform_compression_preserves_speed_and_geometry(v46):
    gr=graph([[1,2],[2,1],[3,2],[2,3]],[(0,2,10),(1,3,10)])
    m=v46.horizon_solver;st=np.array([[0,1],[2,1],[2,3]])
    t=np.r_[0,np.cumsum(m.minimum_ticks(gr[0][st[:-1]],gr[0][st[1:]],cfg(),1).max(1))]
    assert np.array_equal(t,[0,250,500])
    p=m.pad([m.expand(gr[0],st[:,i],t,1,cfg()) for i in range(2)])
    assert m.strict_certificate(p,cfg())['continuous_pair_certificate']
    vel=np.diff(p,axis=1)/cfg().dt;acc=np.diff(vel,axis=1)/cfg().dt
    assert np.linalg.norm(vel,axis=2).max()<=1+1e-9
    assert np.linalg.norm(acc,axis=2).max()<=2+1e-8

def test_bundle_event_shift_preserves_pair_certificate(v46):
    gr=graph([[1,2],[2,1],[3,2],[2,3]],[(0,2,10),(1,3,10)])
    m=v46.fine_solver;r={}
    for i,t in [(0,100),(1,250)]:
        ids=np.array([i,i,i+2],np.int32);ticks=np.array([0,t,t+250],np.int32)
        r[i]=m.Route(ids,ticks,m.expand(gr[0],ids,ticks,1,cfg()))
    assert not m.pair_hit(r[0],r[1],cfg())
    new,witness,_=m.bundle_shift(r,1,0,80,gr,cfg(),time.perf_counter()+2)
    assert new is not None and set(new)=={0,1} and witness
    assert not m.pair_hit(new[0],new[1],cfg())
    assert all(new[i].ticks[-1]==r[i].ticks[-1]-80 for i in new)

def test_adaptive_joint_safe(v46):
    gr=graph([[1,2],[2,1],[3,2],[2,3]],[(0,2,10),(1,3,10)])
    m=v46.adaptive_solver;st,t,stats,_=m.plan_graph(gr,2,cfg(),25,10,80,0,1.,12,1)
    assert stats['found'] and np.array_equal(st[-1],[2,3])
    p=m.pad([m.expand(gr[0],st[:,i],t,25,cfg()) for i in range(2)])
    assert m.strict_certificate(p,cfg())['continuous_pair_certificate']

def test_transaction_blocked_root_does_not_erase_unrelated_progress(v46):
    # Robot0 has a route but it crosses an immobile blocker (robot1).
    # Robot2 can move separately. Every committed macro state remains safe.
    gr=graph([[0,0],[1,0],[3,3],[2,0],[1,0],[4,3]],[(0,3,10),(1,4,1),(2,5,6)])
    m=v46.transaction_solver
    st,t,stats,rc=m.plan_graph(gr,3,cfg(),25,10,40,0,1.,1,0)
    assert len(st)>=2 and stats['generated_successors']>0 and st[-1,2]==5
    assert not stats['found']
    p=m.pad([m.expand(gr[0],st[:,i],t,25,cfg()) for i in range(3)])
    assert m.strict_certificate(p,cfg())['continuous_pair_certificate']
