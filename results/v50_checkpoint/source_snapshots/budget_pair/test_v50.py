import pathlib,sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from direction_policy import DirectionPolicy,certificate_matrix

def test_direction_certificates_and_dynamic_demands():
    n=3;cut=np.zeros((2*n,n),bool);contact=cut.copy()
    cert=certificate_matrix(n,[dict(robot=0,kind='goal',agents=[1]),dict(robot=0,kind='start',agents=[2])])
    p=DirectionPolicy(cut,cert,contact)
    assert p.select(0,{2:None},0)[0]  # goal blocks outstanding 1
    assert not p.select(0,{1:None},3)[0]  # start blocks outstanding 2
    p.record(0,False,False)
    assert p.select(0,{1:None},0)[0]  # failed forward -> diversify
    p.record(0,True,True)
    assert not p.select(0,{1:None},0)[0]

def test_shrink_wait_preserves_motion_durations():
    from wait_compression import advance_wait,Route,expand,CRPRConfig,_load_config
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));xy=np.array([[0.,0.],[2.,0.],[4.,0.]])
    ids=np.array([0,0,1,1,2],np.int32);ticks=np.array([0,8,18,24,34],np.int32)
    q=Route(ids,ticks,expand(xy,ids,ticks,25,cfg))
    z=advance_wait(q,0,8,xy,25,cfg)
    assert z.ids.tolist()==[0,1,1,2] and z.ticks.tolist()==[0,10,16,26]
    z=advance_wait(q,2,3,xy,25,cfg)
    assert z.ticks.tolist()==[0,8,18,21,31]
    assert np.array_equal(z.samples[-1],q.samples[-1])

def test_reverse_cache_same_route_and_certificate():
    import time
    from reverse_cache import ReverseReservationCache
    from reverse_time import reverse_graph,reverse_plan
    from wait_compression import Route,expand,CRPRConfig,_load_config
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    xy=np.array([[0,1],[1,0],[2,1],[1,2]],float)
    graph=(xy,np.array([0,1,2,3,4],np.int32),np.array([2,3,0,1],np.int32),np.array([10,10,10,10],np.int32))
    rg,perm=reverse_graph(graph,2);cap=40
    p=Route(np.array([1,3],np.int32),np.array([0,10],np.int32),expand(xy,[1,3],[0,10],25,cfg))
    c=ReverseReservationCache(graph,rg,perm,cap,25,cfg,2)
    q,*_=reverse_plan(graph,rg,perm,0,2,cap,25,{1:p},cfg,time.perf_counter()+3)
    z,*_=c.plan(0,2,{1:p},time.perf_counter()+3)
    assert np.array_equal(q.ids,z.ids) and np.array_equal(q.ticks,z.ticks) and np.array_equal(q.samples,z.samples)
    c.plan(0,2,{1:p},time.perf_counter()+3)
    assert c.hits==1 and c.misses==1

def test_event_closure_requires_full_compatible_assignment():
    import time
    from wait_compression import Route,expand,CRPRConfig,_load_config,Pool
    from closure_compression import reduce_one,add_wait
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    xy=np.array([[0.,0.],[0.,3.],[2.,0.],[2.,3.]])
    def make(ids,t):
        ids=np.array(ids,np.int32);t=np.array(t,np.int32)
        return Route(ids,t,expand(xy,ids,t,25,cfg))
    routes={0:make([0,0,2],[0,4,14]),1:make([1,3],[0,10])}
    out,log=reduce_one(routes,xy,25,cfg,time.perf_counter()+3)
    assert len(out)==2 and max(q.ticks[-1] for q in out.values())==13
    assert not Pool(2,cfg,25).conflict(out[0],out[1])
    delayed=add_wait(routes[1],0,2,xy,25,cfg)
    assert delayed.ids.tolist()==[1,1,3] and delayed.ticks.tolist()==[0,2,12]
