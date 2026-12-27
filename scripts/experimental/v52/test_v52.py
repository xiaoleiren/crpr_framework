from pathlib import Path
import sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gate_schedule import run_schedule,edge_windows,terminal_admission,prepare,select_schedule
from cached_wait import WaitCache
from light_support import CRPRConfig,_load_config,Route,expand,Pool,native_plan
from witness_solver import initialize
from resources import crossing_data

def test_cache_no_conflict_and_fixed_reservation():
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));n=2
    xy=np.array([[0.,1.],[1.,0.],[2.,1.],[1.,2.],[0.,0.],[2.,0.]])
    pairs=np.array([(0,2),(2,0),(1,3),(3,1),(0,4),(4,0),(4,5),(5,4),(5,2),(2,5)],np.int32)
    pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
    graph=(xy,np.r_[0,np.cumsum(np.bincount(pairs[:,0],minlength=len(xy)))].astype(np.int32),np.ascontiguousarray(pairs[:,1]),np.full(len(pairs),10,np.int32))
    p=Route(np.array([1,3],np.int32),np.array([0,10],np.int32),expand(xy,[1,3],[0,10],25,cfg))
    cache=WaitCache(cfg,25,40)
    for fixed in ({1:p},{1:p},{}):
        q,_,rc,_=cache.plan(graph,0,n,fixed,time.perf_counter()+2)
        z,_,rz,_=native_plan(graph,0,n,40,25,fixed,cfg,time.perf_counter()+2,sipp=True)
        assert (rc>0)==(rz>0)
        if q is not None:
            assert all(not Pool(n,cfg,25).conflict(q,v) for v in fixed.values())
    assert cache.stats[0]>0
    # Changed reservation with same owner must not reuse old token.
    p2=Route(np.array([1,1,3],np.int32),np.array([0,5,15],np.int32),expand(xy,[1,1,3],[0,5,15],25,cfg))
    assert cache.token(graph,p)!=cache.token(graph,p2)

def test_event_schedule_all_crossings_and_active_pair_certificates(tmp_path):
    from src.instances import make_instance
    file=tmp_path/'Narrow_N50_i18001.npz'
    make_instance(file,'Narrow',50,18001,_load_config('config_v41.yaml'))
    d,cfg,g,cap,stride,_,order,_=initialize(file,'staggered')
    prep=prepare(d,g,cfg,stride,cap)
    s,trials=select_schedule(prep,len(order),cap,time.perf_counter()+5)
    assert s['missing_events']==0 and s['late_ticks']==0
    allslots=[z for row in s['slots'] for z in row]
    for i,row in enumerate(s['slots']):
        assert [(z['gate'],z['direction']) for z in row]==prep[2][i]
        for a,b in zip(row,row[1:]):
            assert b['tick']>=a['tick']+a['duration']+prep[3][a['exit'],b['entry']]
        for z in row:assert z['tick']<=z['latest']
    for k in range(len(prep[0])):
        opts,safe,maxdur=prep[1][k]
        seq=sorted([z for z in allslots if z['gate']==k],key=lambda a:a['tick'])
        for i,a in enumerate(seq):
            for b in seq[i+1:]:
                lag=b['tick']-a['tick']
                if lag<=maxdur:assert safe[(a['direction'],a['track']),(b['direction'],b['track'])][lag]
    for row in s['slots']:
        lo,hi=edge_windows(g,prep[0],cfg,cap,row,strict=True,slack=0)
        for z in row:assert lo[z['edge']]<=z['tick']<=hi[z['edge']]
    due,release=terminal_admission(prep,s,d,cfg,stride,cap)
    assert len(due)==len(order)==len(release) and (release>=0).all() and (due<=cap).all()
    assert (release>0).any() or (due<cap).any()

def test_cached_reverse_orientation_not_same_token():
    from light_support import reverse_graph,ReverseReservationCache
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    xy=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
    graph=(xy,np.arange(5,dtype=np.int32),np.array([2,3,0,1],np.int32),np.full(4,8,np.int32))
    rg,perm=reverse_graph(graph,2)
    q=Route(np.array([0,2],np.int32),np.array([0,8],np.int32),expand(xy,[0,2],[0,8],25,cfg))
    cache=WaitCache(cfg,25,40);rv=ReverseReservationCache(graph,rg,perm,40,25,cfg).fixed(q)
    assert cache.token(graph,q)!=cache.token(rg,rv)
