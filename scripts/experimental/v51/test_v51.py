import pathlib,sys,time
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from witness_solver import (Route,Pool,soft_proposal,actual_blockers,expand,CRPRConfig,_load_config)
from core_probe import shrink_core
from gate_throughput import stream_headway,transit_pair_ok

def cfg():
    return CRPRConfig.from_mapping(_load_config('config_v41.yaml'))

def test_irreducible_core_vs_unknown():
    def query(ids):return -1 if {1,3}.issubset(ids) else 2
    c=shrink_core([0,1,2,3],query)
    assert c['status']=='irreducible' and c['core']==[1,3]
    def unknown(ids):return -2 if ids==[1] else -1 if {1,3}.issubset(ids) else 2
    assert shrink_core([1,3],unknown)['status']=='unverified'

def test_soft_path_is_proposal_not_committed_collision():
    # Two perpendicular 2m routes; original cap forces simultaneous motion.
    c=cfg();xy=np.array([[0,1],[1,0],[2,1],[1,2]],float)
    graph=(xy,np.array([0,1,2,3,4],np.int32),np.array([2,3,0,1],np.int32),np.array([10]*4,np.int32))
    p=Route(np.array([1,3],np.int32),np.array([0,10],np.int32),expand(xy,[1,3],[0,10],25,c))
    q,rc,st=soft_proposal(graph,0,2,10,25,{1:p},c,time.perf_counter()+2,[1.])
    assert rc>0 and q is not None and q.ticks[-1]==10
    assert actual_blockers(q,{1:p},Pool(2,c,25))==[1]
    assert actual_blockers(q,{},Pool(2,c,25))==[]

def test_same_direction_stream_checks_all_overlapping_pairs():
    c=cfg();xy=np.array([[0.,0.],[4.,0.],[0.,.55],[4.,.55]])
    p=expand(xy,[0,1],[0,18],25,c);q=expand(xy,[2,3],[0,18],25,c)
    a=stream_headway([p],25,c);b=stream_headway([p,q],25,c)
    assert a==4 and b==2
    assert not transit_pair_ok(p,p,2,25,c)
    assert transit_pair_ok(p,p,4,25,c)

def test_light_reverse_cache_matches_historical_cache():
    import importlib.util
    from light_support import reverse_graph,ReverseReservationCache
    sys.path.insert(0,str(HERE.parent/'v50'))
    sys.path.insert(0,str(HERE.parent/'v49'))
    from reverse_cache import ReverseReservationCache as Old
    c=cfg();xy=np.array([[0,1],[1,0],[2,1],[1,2]],float)
    graph=(xy,np.array([0,1,2,3,4],np.int32),np.array([2,3,0,1],np.int32),np.array([10]*4,np.int32))
    rg,perm=reverse_graph(graph,2)
    p=Route(np.array([1,3],np.int32),np.array([0,10],np.int32),expand(xy,[1,3],[0,10],25,c))
    a=ReverseReservationCache(graph,rg,perm,40,25,c);b=Old(graph,rg,perm,40,25,c)
    q,_,rc,_=a.plan(0,2,{1:p},time.perf_counter()+2);z,_,rs,_=b.plan(0,2,{1:p},time.perf_counter()+2)
    assert rc==rs and np.array_equal(q.ids,z.ids) and np.array_equal(q.ticks,z.ticks) and np.array_equal(q.samples,z.samples)
