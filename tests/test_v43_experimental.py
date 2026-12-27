"""V43 native planning and path-relinking regression gates."""
import importlib, pathlib, shutil, subprocess, sys, time
import numpy as np
import pytest
from types import SimpleNamespace

@pytest.fixture(scope='module')
def v43(tmp_path_factory):
    src=pathlib.Path(__file__).resolve().parents[1]/'scripts/experimental/v43'
    d=tmp_path_factory.mktemp('v43')
    for p in src.glob('*.py'):shutil.copy2(p,d/p.name)
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(src/'kernel.cpp'),'-o',str(d/'kernel.so')],check=True)
    names=['roadmap_probe','graph','solver','relink','audit']
    old={n:sys.modules.pop(n,None) for n in names}
    sys.path.insert(0,str(d))
    try:yield SimpleNamespace(**{n:importlib.import_module(n) for n in names})
    finally:
        sys.path.remove(str(d))
        for n in names:
            sys.modules.pop(n,None)
            if old[n] is not None:sys.modules[n]=old[n]

def cfg():return SimpleNamespace(dt=.01,v_max=1.,a_max=2.,r_agent=.3)

def graph(v43):
    xy=np.array([[1.,2.],[3.,2.],[2.,1.],[2.,3.]])
    # Agent 0 start -> goal is node 2 when n=2; crossing reserved path
    xy=np.array([[1.,2.],[2.,1.],[3.,2.],[2.,3.]])
    return xy,np.array([0,1,2,3,4],np.int32),np.array([2,3,0,1],np.int32),np.array([10]*4,np.int32)

def route(v43,xy,ids,ticks):
    ids=np.asarray(ids,np.int32);ticks=np.asarray(ticks,np.int32)
    return v43.solver.Route(ids,ticks,v43.solver.expand(xy,ids,ticks,25,cfg()))

def exact_hit(a,b):
    H=max(len(a),len(b));a=a[np.minimum(np.arange(H),len(a)-1)];b=b[np.minimum(np.arange(H),len(b)-1)]
    q=a[:-1]-b[:-1];w=a[1:]-b[1:]-q
    ww=np.sum(w*w,axis=1);u=np.clip(np.divide(-np.sum(q*w,axis=1),ww,out=np.zeros_like(ww),where=ww>0),0,1)
    return bool(np.any(np.linalg.norm(q+u[:,None]*w,axis=1)<(.6+2*.01**2/4+1e-9)))

@pytest.mark.parametrize('sipp',[False,True])
def test_crossing_wait(v43,sipp):
    gr=graph(v43);reserved=route(v43,gr[0],[1,3],[0,10])
    p,st,code,votes=v43.solver.native_plan(gr,0,2,100,25,{1:reserved},cfg(),time.perf_counter()+2,sipp=sipp)
    assert p is not None and p.ticks[-1]>10
    assert not exact_hit(p.samples,reserved.samples)
    assert v43.solver.strict_certificate(v43.solver.pad([p.samples,reserved.samples]),cfg())['continuous_pair_certificate']

def test_native_pair_matches_fine_oracle(v43):
    xy=graph(v43)[0];a=route(v43,xy,[0,2],[0,10]);ev=v43.relink.Evaluator(cfg(),25)
    for delay in range(12):
        b=route(v43,xy,[1,1,3],[0,delay+1,delay+11])
        assert bool(ev.hit(a,b))==exact_hit(a.samples,b.samples)

def test_pure_swept_collision(v43):
    # Endpoints individually separated, relative chord crosses; independent
    # certificate must reject even though endpoint-only would accept.
    p=np.array([[[0.,0.],[1.,0.]],[[1.,0.],[0.,0.]]])
    assert not v43.solver.strict_certificate(p,cfg())['continuous_pair_certificate']

def test_relink_hamming_and_random_budget(v43):
    xy=np.array([[i,0.] for i in range(12)],float)
    a={i:route(v43,xy,[i,i],[0,1]) for i in range(6)}
    b={i:route(v43,xy,[i,i],[0,2]) for i in range(6)}
    ev=v43.relink.Evaluator(cfg(),25);m=ev.matrix(a);ar=v43.relink.Archive();ar.insert(a,m);ar.insert(b,ev.matrix(b))
    _,_,e=v43.relink.recombine(a,m,ar,ev,np.random.default_rng(0),'relink',time.perf_counter()+2,steps=3,width=4)
    assert len(e)==3 and all(x['guide_distance_after']==x['guide_distance_before']-1 for x in e)
    _,_,r=v43.relink.recombine(a,m,ar,ev,np.random.default_rng(0),'random',time.perf_counter()+2,steps=3,width=4)
    assert len(r)==3 and all(x['candidate_evaluations']<=4 for x in e+r)

def test_primitive_reconstruction_and_tamper(v43):
    from src.instances import instance_hash
    xy=graph(v43)[0];d=dict(starts=xy[[0,1]],goals=xy[[2,3]],bounds=np.array([5.,5.]),rectangles=np.empty((0,4)),radius=.3,dt=.01,v_max=1.,a_max=2.,env_name='Narrow')
    d['instance_hash']=instance_hash(d)
    a=route(v43,xy,[0,2],[0,10]);b=route(v43,xy,[1,1,3],[0,6,16])
    p=v43.solver.pad([a.samples,b.samples])
    z=dict(paths=p,nodes=xy,primitive_offsets=np.array([0,2,5]),primitive_nodes=np.r_[a.ids,b.ids],primitive_ticks=np.r_[a.ticks,b.ticks],stride=25,reverse=False,dt=.01,instance_hash=d['instance_hash'])
    assert v43.audit.primitive_check(d,z,cfg())['primitive_ok']
    z['paths']=p.copy();z['paths'][0,15,0]+=.002
    with pytest.raises(ValueError,match='primitive/sample mismatch'):v43.audit.primitive_check(d,z,cfg())
    z['paths']=p;z['primitive_ticks']=z['primitive_ticks'].copy();z['primitive_ticks'][1]=1
    with pytest.raises(ValueError,match='infeasible primitive duration'):v43.audit.primitive_check(d,z,cfg())
