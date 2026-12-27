"""V48 structural and native regression tests; never validate by partial score."""
import pathlib,sys,subprocess,importlib,shutil,json
from types import SimpleNamespace
import numpy as np
import pytest
from src.environment import Environment
from src.geometry import Rectangle
from src.instances import instance_hash
from src.config import CRPRConfig

@pytest.fixture(scope='module')
def modules(tmp_path_factory):
    root=pathlib.Path(__file__).resolve().parents[1]/'scripts/experimental'
    d=tmp_path_factory.mktemp('v48')
    for v in ('v44','v47','v48'):
        (d/v).mkdir()
        for p in (root/v).glob('*'):
            if p.suffix in ('.py','.cpp'):shutil.copy2(p,d/v/p.name)
    for v,src,so in [('v44','kernel.cpp','kernel.so'),('v47','events.cpp','events.so'),('v48','resource_kernel.cpp','resource_kernel.so'),('v48','parking_kernel.cpp','parking_kernel.so'),('v48','cut_kernel.cpp','cut_kernel.so')]:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(d/v/src),'-o',str(d/v/so)],check=True)
    names=['roadmap_probe','graph','solver','event_solver','resources','cut_certificate','cut_deadlines','express','parking','joint_parking','resource_solver','parking_solver','cut_solver','event_lower_bound']
    old={n:sys.modules.pop(n,None) for n in names};path=sys.path.copy();sys.path.insert(0,str(d/'v48'))
    try:yield SimpleNamespace(**{n:importlib.import_module(n) for n in names[4:]})
    finally:
        sys.path[:]=path
        for n in names:
            sys.modules.pop(n,None)
            if old[n] is not None:sys.modules[n]=old[n]

def cfg():return SimpleNamespace(dt=.01,v_max=1.,a_max=2.,r_agent=.3)
def env():
    return Environment('Narrow',11.,5.,[Rectangle(5,0,6,1.9),Rectangle(5,3.1,6,5.)])

def test_physical_separator_certificate(modules,tmp_path):
    c=modules.cut_certificate
    s=np.array([[3.,1.],[2.,2.5]]);g=np.array([[5.5,2.5],[8.,2.5]])
    d=dict(starts=s,goals=g,bounds=np.array([11.,5.]),rectangles=np.array([[5,0,6,1.9],[5,3.1,6,5.]]),
           radius=.3,dt=.01,v_max=1.,a_max=2.,env_name='Narrow',instance_id=0,domain='continuous')
    d['instance_hash']=instance_hash(d);p=tmp_path/'case.npz';np.savez(p,**d)
    result=c.certificate(p)
    assert result['goal_blockers']==1
    q=result['certificates'][0]
    assert q['kind']=='goal' and q['agents']==[1] and q['clearance_margin_m']>.29
    e=modules.event_lower_bound.event_bound(p)
    assert e['dag'] and e['certificate_precedences']==1 and e['longest_necessary_path_s']>=6.

def test_not_full_wall_no_certificate(modules):
    c=modules.cut_certificate
    e=Environment('Narrow',11.,5.,[Rectangle(5,0.8,6,1.9),Rectangle(5,3.1,6,5.)])
    assert not c.full_wall(e,0,5.5,2.2,2.8,.3)

def test_macros_and_express_edges_preserve_actual_endpoints_and_clearance(modules):
    m=modules.resources;e=env();s=np.array([[2.,2.],[2.,4.]]);g=np.array([[8.,2.],[8.,4.]])
    a,gates,k=m.graph_with_transit(e,s,g,cfg(),.25,False)
    b,_,k2=m.graph_with_transit(e,s,g,cfg(),.25,True)
    x,_,_=modules.express.express_graph(e,s,g,cfg(),.25)
    assert k2>0 and len(b[2])>len(a[2])
    np.testing.assert_array_equal(x[0][:4],np.r_[s,g])
    src=np.repeat(np.arange(len(x[0])),np.diff(x[1]))
    assert m.clearance(x[0][src],x[0][x[2]],e,.3).all()
    assert any(np.linalg.norm(b[0][np.repeat(np.arange(len(b[0])),np.diff(b[1]))]-b[0][b[2]],axis=1)>3.0)

def test_direction_windows_both_directions(modules):
    m=modules.resources;e=env();s=np.array([[2.,2.5]]);g=np.array([[8.,2.5]])
    graph,gates,k=m.graph_with_transit(e,s,g,cfg(),.25,True)
    lo,hi=m.windows(graph,gates,cfg(),100,[(1,40)])
    for ix,di,offset in m.crossing_data(graph,gates,cfg()):
        assert np.all(hi[ix[di>0]]+offset[di>0]<=40+1e-8)
        assert np.all(lo[ix[di<0]]+offset[di<0]>=41-1e-8)

def test_cut_deadline_owner_and_bound(modules):
    lo=np.zeros(4,np.int32);hi=np.full(4,20,np.int32)
    r=SimpleNamespace(ticks=np.array([0,4]))
    new,owners=modules.cut_deadlines.combine(hi,{7:r},{7:(np.array([1,2]),np.array([2.2,1.0]),2)})
    assert new[1]==1 and new[2]==3 and owners.tolist()==[-1,0,0,-1]
    np.testing.assert_array_equal(hi,[20]*4)

def tiny():
    xy=np.array([[1.,1.],[2.,1.],[3.,1.]])
    return xy,np.array([0,1,3,4],np.int32),np.array([1,0,2,1],np.int32),np.array([6,6,6,6],np.int32)

def test_native_cut_deadline_proves_graph_failure(modules):
    m=modules.cut_solver;g=tiny()
    # Owner reaches the blocking terminal before this agent could use
    # edge 1->2. This constructs a graph constraint, not a real instance.
    dummy=SimpleNamespace(ticks=np.array([0,2]),samples=np.tile([9.,9.],(51,1)))
    q,st,rc,votes=m.plan(g,0,2,30,25,{1:dummy},cfg(),__import__('time').perf_counter()+1,
        np.zeros(4,np.int32),np.full(4,30,np.int32),rev=np.array([1,0,3,2],np.int32),
        cn={1:(np.array([2]),np.array([1.5]),1)})
    assert q is None and rc==-1 and st[4]==6 and votes[0]>0

def test_parking_suffix_starts_at_nonzero_tick(modules):
    m=modules.parking_solver;g=tiny()
    q,st,rc,votes=m.plan(g,0,2,30,25,{},cfg(),__import__('time').perf_counter()+1,
        np.zeros(4,np.int32),np.full(4,30,np.int32),start=1,goal=2,start_tick=7)
    assert rc>0 and q.ticks[0]==7 and q.ticks[-1]==13
    np.testing.assert_allclose(q.samples[0],g[0][1]);np.testing.assert_allclose(q.samples[-1],g[0][2])
