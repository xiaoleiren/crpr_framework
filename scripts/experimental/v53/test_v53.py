from pathlib import Path
import sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fragments import Task,piece,plan,clash,assemble
from light_support import CRPRConfig,_load_config

def cfg():return CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
def sample():
    xy=np.array([[0.,0.],[1.,0.],[2.,0.],[1.,1.],[1.,-1.]],np.float64)
    ns=[(0,1),(1,0),(1,2),(2,1),(1,3),(3,1),(1,4),(4,1)]
    ns=np.asarray(sorted(ns),np.int32);off=np.r_[0,np.cumsum(np.bincount(ns[:,0],minlength=5))].astype(np.int32)
    return xy,off,np.ascontiguousarray(ns[:,1]),np.full(len(ns),6,np.int32)
def test_active_endpoints_and_no_phantom_occupation():
    c=cfg();g=sample();mask=np.ones(len(g[2]),np.uint8)
    t=Task(('f',0,0),0,0,1,0,6,0,'approach')
    future=piece(1,g[0],[1],[7],25,c)
    q,rc,_,_=plan(g,t,mask,{'future':future},c,25,time.perf_counter()+1)
    assert rc>0 and not clash(q,future,25,c)
    at_end=piece(1,g[0],[1],[6],25,c)
    q,rc,_,_=plan(g,t,mask,{'endpoint':at_end},c,25,time.perf_counter()+1)
    assert q is None and rc==-1
    past=piece(1,g[0],[0],[0],25,c)
    late=Task(('f',0,1),0,0,1,1,7,0,'approach')
    q,rc,_,_=plan(g,late,mask,{'past':past},c,25,time.perf_counter()+1)
    assert rc>0 and not clash(q,past,25,c)

def test_reverse_and_closed_interval_contact():
    c=cfg();g=sample();mask=np.ones(len(g[2]),np.uint8)
    t=Task(('f',0,0),0,0,2,0,20,0,'approach')
    # Occupancy of central node only at t=6: forward solution must avoid it.
    p=piece(1,g[0],[1],[6],25,c)
    for back in (False,True):
        q,rc,_,_=plan(g,t,mask,{'p':p},c,25,time.perf_counter()+1,back)
        assert rc>0 and q.begin==0 and q.end==20 and not clash(q,p,25,c)

def test_zero_duration_is_point():
    c=cfg();g=sample();mask=np.ones(len(g[2]),np.uint8)
    t=Task(('f',0,0),0,1,1,5,5,0,'approach')
    q,rc,_,_=plan(g,t,mask,{},c,25,time.perf_counter()+1)
    assert rc==1 and len(q.samples)==1
    p=piece(1,g[0],[1],[5],25,c)
    assert plan(g,t,mask,{'p':p},c,25,time.perf_counter()+1)[0] is None

def test_temporal_sweep_and_future_new_reservation():
    c=cfg();g=sample();mask=np.ones(len(g[2]),np.uint8)
    t=Task(('f',0,0),0,0,2,0,12,0,'approach')
    # Perpendicular motion crosses central node at the only arrival tick.
    p=piece(1,g[0],[3,1,4],[0,6,12],25,c)
    assert plan(g,t,mask,{'p':p},c,25,time.perf_counter()+1)[0] is None

def test_assembly_exact_seam_and_goal_hold():
    c=cfg();g=sample()
    # agent0 start=0 goal=1; split at intermediate node 2.
    a=Task(('f',0,0),0,0,2,0,12,0,'a');b=Task(('f',0,1),0,2,1,12,24,0,'b')
    p=piece(0,g[0],[0,1,2],[0,6,12],25,c)
    q=piece(0,g[0],[2,1,1],[12,18,24],25,c)
    r=assemble(1,[a,b],{}, {a.key:p,b.key:q},g,c,25,24)[0]
    assert list(r.ticks)==[0,6,12,18]
    assert np.allclose(r.samples[-1],g[0][1])

def test_native_active_clash_matches_independent_fine_predicate():
    from fragments import fast_clash
    c=cfg();g=sample()
    # Multiple active intervals, including single-point endpoints.
    for t in range(0,16):
        p=piece(0,g[0],[0,1,2],[0,6,12],25,c)
        q=piece(1,g[0],[3,1,4],[t,t+6,t+12],25,c)
        assert fast_clash(p,q,25,c)==clash(p,q,25,c)
        z=piece(1,g[0],[1],[t],25,c)
        assert fast_clash(p,z,25,c)==clash(p,z,25,c)

def test_slot_exchange_preserves_certified_transit_multiset():
    from reassign import exchanged
    def z(t):return dict(gate=0,direction=1,track=t%2,tick=t,duration=18,edge=2,entry=3,exit=4,latest=100)
    s=dict(slots=[[z(5)],[z(8)]])
    w=exchanged(s,0,0,1,0)
    key=lambda ss:sorted(tuple(p[k] for k in ('gate','direction','track','tick','duration','edge','entry','exit')) for row in ss['slots'] for p in row)
    assert key(s)==key(w) and s['slots'][0][0]['tick']==5 and w['slots'][0][0]['tick']==8

def test_room_mask_disallows_cross_region_edge():
    c=cfg();g=sample();mask=np.ones(len(g[2]),np.uint8)
    mask[2:4]=0 # remove both outgoing branches from central node (and below restore symmetry)
    src=np.repeat(np.arange(len(g[0])),np.diff(g[1]))
    mask=((src==0)&(g[2]==1)| (src==1)&(g[2]==0)).astype(np.uint8)
    t=Task(('f',0,0),0,0,2,0,20,0,'transfer')
    assert plan(g,t,mask,{},c,25,time.perf_counter()+1)[0] is None
