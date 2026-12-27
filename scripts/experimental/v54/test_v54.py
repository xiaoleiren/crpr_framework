from pathlib import Path
import sys,time,itertools
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'v53'))
from fragments import Task,piece,fast_clash,plan
from light_support import CRPRConfig,_load_config,Route,expand
from joint_repair import constrained,joint,action,first_hit
from geometry_retime import solve_template,template
from retime_oracle import bfs_pair
from capacity_schedule import occupancy,pressure

def cfg():return CRPRConfig.from_mapping(_load_config('config_v41.yaml'))

def graph(xy,edges):
    xy=np.array(xy,np.float64);edges=np.array(sorted(edges),np.int32).reshape(-1,2)
    off=np.r_[0,np.cumsum(np.bincount(edges[:,0],minlength=len(xy)))].astype(np.int32)
    return xy,off,np.ascontiguousarray(edges[:,1]),np.full(len(edges),6,np.int32)

def test_wait_ban_and_move_ban_forward_reverse():
    g=graph([[0,0],[1,0]],[(0,1),(1,0)]);c=cfg();mask=np.ones(len(g[2]),np.uint8)
    t=Task(('f',0,0),0,0,1,10,18,0,'approach')
    q,rc=constrained(g,t,mask,{},c,25,time.perf_counter()+1,[(0,1,10,6),(0,0,10,1)])
    assert q is None and rc==-1
    for back in (False,True):
        q,rc=constrained(g,t,mask,{},c,25,time.perf_counter()+1,[(0,1,10,6)],back)
        assert rc>0 and all(not(u==0 and v==1 and a==10) for u,v,a in zip(q.ids[:-1],q.ids[1:],q.ticks[:-1]))
    q,rc=constrained(g,Task(('f',0,0),0,0,0,0,2,0,'local'),mask,{},c,25,time.perf_counter()+1,[(0,0,0,1)])
    assert q is None and rc==-1

def test_joint_crossing_wait_branched():
    g=graph([[0,1],[1,0],[1,1],[2,1],[1,2]],[(0,2),(2,0),(1,2),(2,1),(2,3),(3,2),(2,4),(4,2)])
    c=cfg();mask=np.ones(len(g[2]),np.uint8)
    tasks=[Task(('f',0,0),0,0,3,0,30,0,'local'),Task(('f',1,0),1,1,4,0,30,0,'local')]
    q,rep=joint(g,tasks,[mask],{},c,25,time.perf_counter()+2,node_limit=1000)
    assert q is not None and rep['status']=='FEASIBLE' and not fast_clash(*q.values(),25,c)

def fixed_fixture(swap):
    xy=np.array([[0.,0.],[2.,0.],[2.,0.] if swap else [0.,2.],[0.,0.] if swap else [2.,2.]],np.float64)
    g=(xy,None,None,None);c=cfg();geom={}
    for i in range(2):
        ids=np.array([i,i+2],np.int32);ticks=np.array([0,10],np.int32);geom[i]=Route(ids,ticks,expand(xy,ids,ticks,25,c))
    return c,g,geom

def test_fixed_geometry_positive_and_negative_bfs():
    for swap in (False,True):
        c,g,geom=fixed_fixture(swap)
        p,r=solve_template({},c,g,40,25,{'slots':[[],[]]},geom,None,time.perf_counter()+4,False)
        b=bfs_pair(g[0],[template(z) for z in geom.values()],c,25,40,time.perf_counter()+2)
        if swap:assert p is None and r['status']=='INFEASIBLE_FIXED_GEOMETRY' and b['status']=='INFEASIBLE'
        else:assert p is not None and r['status']=='FEASIBLE' and b['status']=='FEASIBLE'

def test_occupancy_counts_final_hold_and_excludes_transit():
    # 2 agents start in rooms 0/1; one crosses, both remain in room 1.
    m=([0],None,None,None,np.array([0,1,1,1]),None,None)
    s={'slots':[[dict(tick=2,duration=3,exit=2)],[]]}
    assert occupancy(s,m,2,8).tolist()==[[1,1,0,0,0,0,0,0],[1,1,1,1,1,2,2,2]]
    assert pressure(s,m,2,8)==(0,0,2)

def test_constrained_empty_matches_v53():
    c=cfg();g=graph([[0,0],[1,0],[2,0]],[(0,1),(1,0),(1,2),(2,1)])
    mask=np.ones(len(g[2]),np.uint8)
    for t in (11,12,16):
        z=Task(('f',0,0),0,0,2,0,t,0,'local')
        p,rc,_,_=plan(g,z,mask,{},c,25,time.perf_counter()+1)
        q,rc2=constrained(g,z,mask,{},c,25,time.perf_counter()+1)
        assert (rc>0)==(rc2>0)

def test_initial_collision_can_be_retimed():
    c=cfg();xy=np.array([[-1.2,0],[0,-1.2],[1.2,0],[0,1.2]],np.float64)
    geom={}
    for i in range(2):
        ids=np.array([i,i+2],np.int32);tt=np.array([0,12],np.int32)
        geom[i]=Route(ids,tt,expand(xy,ids,tt,25,c))
    p,r=solve_template({},c,(xy,None,None,None),40,25,{'slots':[[],[]]},geom,None,time.perf_counter()+4,False)
    assert p is not None and r['iterations'][0]['pairs']==1 and r['iterations'][-1]['pairs']==0
    assert bfs_pair(xy,[template(z) for z in geom.values()],c,25,40,time.perf_counter()+2)['status']=='FEASIBLE'

def test_three_four_agent_fixed_geometry_cp_vs_tick_bfs():
    from retime_oracle import bfs_joint
    c=cfg();rng=np.random.default_rng(54)
    for n in (3,4):
        for k in range(4):
            # Short fixed paths around a polygon; adjacent endpoints may
            # form wait/goal cycles. Offset targets to avoid coincident
            # same-side anchors and retain original owner assignments.
            theta=np.arange(n)*2*np.pi/n;start=np.c_[1.1*np.cos(theta),1.1*np.sin(theta)]
            goal=start[rng.permutation(n)]*1.04
            xy=np.r_[start,goal];geom={}
            for i in range(n):
                ids=np.array([i,i+n],np.int32)
                length=np.linalg.norm(xy[i]-xy[i+n]);v=min(c.v_max,np.sqrt(length*c.a_max))
                du=max(1,int(np.ceil((2*v/c.a_max+max(0.,length-v*v/c.a_max)/v)/.25)))
                tt=np.array([0,du],np.int32);geom[i]=Route(ids,tt,expand(xy,ids,tt,25,c))
            b=bfs_joint(xy,[template(z) for z in geom.values()],c,25,22,time.perf_counter()+4)
            p,r=solve_template({},c,(xy,None,None,None),22,25,{'slots':[[] for _ in geom]},geom,None,time.perf_counter()+4,False)
            assert b['status']!='UNKNOWN' and r['status']!='UNKNOWN'
            assert (b['status']=='FEASIBLE')==(r['status']=='FEASIBLE')

def test_native_fixed_pair_dp_exact_bfs_crosscheck():
    from geometry_select import geometry,ear
    c=cfg()
    for swap in (False,True):
        c,g,geom=fixed_fixture(swap)
        a,b=[geometry(z,g[0],c,25) for z in geom.values()]
        v=ear(a,b,c,25);q=bfs_pair(g[0],[template(z) for z in geom.values()],c,25,a[-1]+b[-1],time.perf_counter()+2)
        assert (v<0)==(q['status']=='INFEASIBLE')
        if v>=0:assert v==q['ticks']
