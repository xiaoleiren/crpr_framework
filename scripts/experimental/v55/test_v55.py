"""V55 safety controls. No claims of completeness from these fixtures."""
import sys,time
from pathlib import Path
import numpy as np
import pytest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from witness_compress import SerialWitness,pack_moves,score,make_route,Pool,save_raw,load_raw
from src.config import CRPRConfig
from scripts.run_benchmark import _load_config

@pytest.fixture
def cfg():return CRPRConfig.from_mapping(_load_config('config_v41.yaml'))

def graph(points,cfg):
    xy=np.ascontiguousarray(points,dtype=float);n=len(xy);src,nb=np.where(~np.eye(n,dtype=bool));L=np.linalg.norm(xy[src]-xy[nb],axis=1);v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max));T=2*v/cfg.a_max+np.maximum(0,L-v*v/cfg.a_max)/v
    return xy,np.r_[0,np.cumsum(np.bincount(src,minlength=n))].astype(np.int32),np.ascontiguousarray(nb,dtype=np.int32),np.ceil(T/.25-1e-12).astype(np.int32)

def moves(g):
    du={(u,v):int(t) for u,v,t in zip(np.repeat(np.arange(len(g[0])),np.diff(g[1])),g[2],g[3])}
    return [(i,np.array([i,i+2],np.int32),np.array([0,du[i,i+2]],np.int32)) for i in range(2)]

def test_disjoint_packing_parallel(cfg):
    g=graph([[1,1],[1,3],[3,1],[3,3]],cfg);z=pack_moves(g,2,cfg,25,moves(g),time.perf_counter()+2)
    assert score(z)==(10,20)
    assert not Pool(2,cfg,25).conflict(z[0],z[1])

def test_crossing_packing_checks_swept_intervals(cfg):
    g=graph([[1,2],[2,1],[3,2],[2,3]],cfg);m=moves(g)
    same={i:make_route(g[0],ids,ticks,25,cfg) for i,ids,ticks in m}
    assert Pool(2,cfg,25).conflict(same[0],same[1])
    z=pack_moves(g,2,cfg,25,m,time.perf_counter()+2)
    assert 10<score(z)[0]<=20 and not Pool(2,cfg,25).conflict(z[0],z[1])

def test_all_present_swap_with_parking(cfg):
    # Start/goal coordinates cannot be duplicate graph nodes for this fixture;
    # instead goals lie close to the other robot's start, requiring a yield.
    g=graph([[1,1],[3,1],[3,1.1],[1,1.1],[2,2.2],[2,3]],cfg)
    builder=SerialWitness(g,2,cfg,[0,1],2);m,r=builder.build(time.perf_counter()+2,100)
    assert m is not None and r['best_at_goal']==2 and len(m)>2
    z=pack_moves(g,2,cfg,25,m,time.perf_counter()+2)
    assert all(z[i].ids[0]==i and z[i].ids[-1]==i+2 for i in z)
    assert not Pool(2,cfg,25).conflict(z[0],z[1])

def test_packing_checks_stationary_tail(cfg):
    # Move 0 finishes on robot 1's future sweep; the claimed serial move
    # order is unsafe and must not be silently accepted.
    g=graph([[1,1],[2,1],[2,2],[2,3]],cfg)
    with pytest.raises(RuntimeError):pack_moves(g,2,cfg,25,moves(g),time.perf_counter()+2)

def test_witness_roundtrip_and_identity(cfg,tmp_path):
    g=graph([[1,1],[1,3],[3,1],[3,3]],cfg);z=pack_moves(g,2,cfg,25,moves(g),time.perf_counter()+2);p=tmp_path/'a.npz';d={'instance_hash':'fixture'}
    save_raw(z,g,d,cfg,25,p);w=load_raw(p,g,d,cfg,25)
    assert score(w)==score(z) and all(np.array_equal(z[i].samples,w[i].samples) for i in z)
    with pytest.raises(ValueError):load_raw(p,g,{'instance_hash':'other'},cfg,25)

def test_transaction_preserves_complete_owner_set(cfg):
    from lns import improve
    g=graph([[1,1],[1,3],[3,1],[3,3]],cfg);z=pack_moves(g,2,cfg,25,moves(g),time.perf_counter()+2,pack=False)
    assert score(z)[0]==20
    got,r=improve(z,g,cfg,25,10,time.perf_counter()+2,seed=0,mode='random',stop_at_horizon=True)
    assert set(got)=={0,1} and score(got)[0]==10
    assert not Pool(2,cfg,25).conflict(got[0],got[1])
    assert all(got[i].ids[0]==i and got[i].ids[-1]==i+2 for i in got)
