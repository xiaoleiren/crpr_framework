from pathlib import Path
import numpy as np
import pytest
from scripts.baselines.representation import lattice,write_grid,roadmap
from scripts.baselines.native import parse_grid,grid_paths,parse_ccbs
from scripts.revision_suite import prepare
from scripts.run_benchmark import DEFAULT_CONFIG
from src.instances import load_instance

def test_lattice_shared_exact_and_no_snap(tmp_path):
    f,=prepare(tmp_path,"smoke",DEFAULT_CONFIG,"lattice")
    data=load_instance(f)
    m,sc,free,xy,s,g,steps=write_grid(tmp_path,data)
    assert np.allclose(xy[s[:,0],s[:,1]],data["starts"])
    assert np.allclose(xy[g[:,0],g[:,1]],data["goals"])
    assert len(sc.read_text().splitlines())==3
    assert steps*float(data["dt"])*float(data["v_max"])>=np.sqrt(2)*2*float(data["radius"])
    data["starts"][0]+=.001
    with pytest.raises(ValueError,match="not exact"):
        write_grid(tmp_path,data)
    nodes,edges,starts,goals,h=roadmap(data)
    assert np.allclose(nodes[starts],data["starts"])
    assert np.allclose(nodes[goals],data["goals"])
    assert set(edges)=={(b,a) for a,b in edges}

def test_native_formats_and_conflicts(tmp_path):
    log=tmp_path/"paths"
    log.write_text("Agent 0: (0,0)->(0,1)->\nAgent 1: (1,0)->(1,1)->\n")
    p=parse_grid(log,2)
    xy=np.stack(np.meshgrid(np.arange(2),np.arange(2)),axis=-1)
    free=np.ones((2,2),bool)
    s=np.array([[0,0],[1,0]]); g=np.array([[0,1],[1,1]])
    paths,cost=grid_paths(p,free,xy,s,g,2)
    assert cost==2 and paths.shape==(2,3,2)
    log.write_text("solved=1\nsolution=\n0:(0,0),(0,1),\n1:(1,0),(1,1),\n")
    q=parse_grid(log,2,True)
    assert all(np.array_equal(a,b) for a,b in zip(p,q))
    log.write_text("Agent 0: (0,0)->(1,0)->\nAgent 1: (0,1)->(1,1)->\n")
    assert all(np.array_equal(a,b) for a,b in zip(p,parse_grid(log,2,xy_order=True)))
    swapped=[np.array([[0,0],[0,1]]),np.array([[0,1],[0,0]])]
    with pytest.raises(ValueError,match="swap"):
        grid_paths(swapped,free,xy,np.array([[0,0],[0,1]]),np.array([[0,1],[0,0]]),2)
    with pytest.raises(ValueError,match="Missing"):
        parse_grid(log,3)

def test_ccbs_time_scaling_and_wait(tmp_path):
    log=tmp_path/"log.xml"
    log.write_text('<root><log><summary flowtime="2"/><agent number="0"><path><section start_i="0" start_j="0" goal_i="0" goal_j="0" duration="1"/><section start_i="0" start_j="0" goal_i="1" goal_j="0" duration="1"/></path></agent></log></root>')
    data=dict(starts=np.array([[0.,0.]]),goals=np.array([[1.,0.]]),dt=.25,v_max=.5)
    paths,cost=parse_ccbs(log,data,1)
    assert cost==4 and paths.shape==(1,17,2)
    assert np.all(paths[0,:9]==0) and np.allclose(paths[0,-1],[1,0])

def test_native_pilot_has_disjoint_ids():
    from scripts.revision_suite import PROFILES
    assert not set(PROFILES["native_pilot"][2])&set(PROFILES["native_dense"][2])

def test_report_clusters_and_deterministic_pairs():
    import pandas as pd
    from scripts.baselines.report import analyze
    rows=[]
    for idx in range(2):
        for method,seeds in (("CR-PR",range(3)),("EECBS",[0])):
            for seed in seeds:
                rows.append(dict(env_name="Narrow",n_agents=2,instance_id=idx,instance_hash=str(idx),
                    method=method,ablation="full",seed=seed,success=True,strict_success=False,
                    native_success=(method!="CR-PR"),status="success",t_e2e_ms=1,soc_ratio=1,makespan=2))
    summary,paired,residual=analyze(pd.DataFrame(rows),bootstrap=50)
    assert paired.iloc[0].instances==2 and paired.iloc[0].success_difference==0
    assert sorted(summary.runs)==[2,6]
    with pytest.raises(ValueError,match="Unpaired"):
        analyze(pd.DataFrame(rows[:-1]),bootstrap=50)

def test_lattice_circle_clearance_and_domain_hash(tmp_path):
    from scripts.run_benchmark import _load_config
    from src.geometry import signed_rect_distance,segment_to_rect_distance
    from src.instances import make_instance,obstacles_from_arrays
    cfg=_load_config("config_v41.yaml")
    a=tmp_path/"continuous.npz"; b=tmp_path/"lattice.npz"
    make_instance(a,"Office",20,11111,cfg,"continuous")
    make_instance(b,"Office",20,11111,cfg,"lattice")
    data=load_instance(b)
    assert len(data["circles"])==40 and load_instance(a)["instance_hash"]!=data["instance_hash"]
    free,xy,_,_=lattice(data)
    for obs in obstacles_from_arrays(data):
        assert np.all(signed_rect_distance(xy[free],obs)>=float(data["radius"])-1e-12)
    # Explicit circular obstacle between two admissible nodes must block its edge.
    tiny=dict(bounds=np.array([3.,3.]),radius=.3,dt=.1,v_max=1.,rectangles=np.empty((0,4)),
              circles=np.array([[.65,.3,.06]]))
    from scripts.baselines.representation import _lattice_at
    f,xy=_lattice_at(tiny,.7,np.array([.3,.3]))
    assert not (f[0,0] and f[0,1])

def test_batch_escape_and_smoothed_repair():
    from src.geometry import Rectangle,Circle,escape_batch,rect_escape
    from src.config import CRPRConfig
    from src.environment import Environment
    from src.fcl_backend import FCLOracle
    from src.repair_operator import repair_l_beta,_project_path,project_point_feasible
    from src.collision import swept_feasible
    from src.validation import validate_trajectory
    rng=np.random.default_rng(0)
    pts=np.vstack((rng.uniform(.3,5.7,(60,2)),[2.,2.],[3.,3.],[4.,3.]))
    obstacles=[Rectangle(2.,2.,4.,4.),Circle(5.,2.,.5)]
    env=Environment("test",6,6,obstacles)
    for obs in obstacles:
        ds,normals=escape_batch(pts,obs)
        scalar=[rect_escape(p,obs) for p in pts]
        np.testing.assert_allclose(ds,[x[0] for x in scalar])
        np.testing.assert_allclose(normals,[x[1] for x in scalar])
    np.testing.assert_allclose(_project_path(pts,env,.3,.001,float("inf")),
                               [project_point_feasible(p,env,.3,.001) for p in pts],atol=1e-12)
    env=Environment("test",10,10,[])
    x=np.linspace(1,3,81); t=np.linspace(0,1,81)
    a=np.c_[x,1+.07*np.sin(np.pi*t)**2]; b=np.c_[x,np.full(len(t),1.65)]
    paths=np.stack([a,b]); goals=paths[:,-1]
    cfg=CRPRConfig.from_mapping({**DEFAULT_CONFIG,"dt":.1,"K":10,"repair_field":"smoothed","collision_backend":"fcl"})
    oracle=FCLOracle(env,.3)
    assert not swept_feasible(paths,env,.3,oracle=oracle)[0]
    repair=repair_l_beta(a,paths,0,goals,env,cfg,oracle=oracle)
    assert repair.feasible
    trial=paths.copy();trial[0]=repair.trajectory
    m=validate_trajectory(trial,paths[:,0],goals,env,cfg)
    assert m["geometry_ok"] and m["endpoint_ok"] and m["kinematic_ok"]

def test_ccbs_native_action_conflict_before_resampling(tmp_path):
    log=tmp_path/"log.xml"
    log.write_text('<root><log><summary flowtime="2"/><agent number="0"><path><section start_i="0" start_j="0" goal_i="1" goal_j="0" duration="1"/></path></agent><agent number="1"><path><section start_i="1" start_j="0" goal_i="0" goal_j="0" duration="1"/></path></agent></log></root>')
    data=dict(starts=np.array([[0.,0.],[1.,0.]]),goals=np.array([[1.,0.],[0.,0.]]),
              dt=1.,v_max=1.,radius=.3,rectangles=np.empty((0,4)))
    _,_,m=parse_ccbs(log,data,1,True)
    assert not m["native_action_geometry_ok"] and m["native_action_pair_conflicts"]==1


def test_disc_safe_lattice_corner_motion():
    from src.geometry import synchronized_distances
    h=.85; r=.3
    a=np.array([[-h,0.],[0.,0.]])
    b=np.array([[0.,0.],[0.,h]])
    assert synchronized_distances(a,b)[0]==pytest.approx(h/np.sqrt(2))
    assert synchronized_distances(a,b)[0]>2*r
    assert synchronized_distances(a*.61/h,b*.61/h)[0]<2*r

def test_active_target_avoids_frozen_goal():
    from src.objective import select_target_agent
    from src.environment import Environment
    # First agent is already holding its goal. Agent 1 crosses it.
    paths=np.array([[[2.,2.],[2.,2.],[2.,2.]],[[1.,2.],[2.,2.],[3.,2.]]])
    assert select_target_agent(paths,Environment("test",5,5,[]),.3,.1)==0
    assert select_target_agent(paths,Environment("test",5,5,[]),.3,.1,goal_from=[0,2])==1

def test_batched_validation_matches_scalar_obstacle_reference():
    from src.geometry import Circle,Rectangle,segment_to_rect_distance
    from src.environment import Environment
    from src.validation import validate_trajectory
    from src.config import CRPRConfig
    env=Environment("test",8,8,[Circle(2.,2.,.6),Rectangle(4.,4.,5.,5.)])
    cfg=CRPRConfig.from_mapping(DEFAULT_CONFIG)
    rng=np.random.default_rng(42)
    paths=np.array([rng.uniform(.3,7.7,(25,2)) for _ in range(20)])
    paths=np.concatenate((paths,np.array([[[1.,2.9],[3.,2.9]]+[[3.,2.9]]*23,[[3.,3.7],[6.,3.7]]+[[6.,3.7]]*23])))
    for p in paths:
        expected=sum(any(segment_to_rect_distance(a,b,o)<cfg.r_agent-1e-12 for a,b in zip(p[:-1],p[1:])) for o in env.obstacles)
        actual=validate_trajectory(p[None],p[:1],p[-1:],env,cfg)
        assert actual["obstacle_hits"]==expected

def test_best_repair_pass_retains_improvement(monkeypatch):
    import src.repair_operator as op
    from src.config import CRPRConfig
    from src.environment import Environment
    from src.objective import local_conflict_contribution
    env=Environment("test",6,6,[])
    p=np.array([[1.,1.],[2.,1.],[3.,1.]])
    neighbor=np.array([[1.,2.],[2.,1.4],[3.,2.]])
    paths=np.stack([p,neighbor])
    cfg=CRPRConfig.from_mapping({**DEFAULT_CONFIG,"K":2,"repair_best_pass":True})
    monkeypatch.setattr(op,"bidirectional_kinematic_projection",lambda p,*a:p.copy())
    monkeypatch.setattr(op,"swept_feasible",lambda *a,**k:(False,{(0,1)}))
    fields=iter([np.array([[0.,0.],[0.,-1.],[0.,0.]]),np.array([[0.,0.],[0.,1.],[0.,0.]])])
    monkeypatch.setattr(op,"_repulsion_field",lambda *a:next(fields))
    result=op.repair_l_beta(p,paths,0,paths[:,-1],env,cfg)
    assert not result.feasible and result.passes_used==2
    trial=paths.copy();trial[0]=result.trajectory
    assert result.trajectory[1,1]<p[1,1]
    assert local_conflict_contribution(trial,0,env,cfg.r_agent,cfg.dt)<local_conflict_contribution(paths,0,env,cfg.r_agent,cfg.dt)

def test_vectorized_independent_reference_distance_matches_scalar():
    from src.validation import _reference_distances
    from src.geometry import Rectangle,Circle,segment_to_rect_distance
    rng=np.random.default_rng(12)
    a=rng.uniform(-2,4,(500,2)); b=rng.uniform(-2,4,(500,2))
    a=np.vstack((a,[0.,0.],[1.,1.],[-1.,0.3],[-1.,1.3],[.5,.5],[0.,1.]))
    b=np.vstack((b,[0.,0.],[1.,1.],[2.,0.3],[2.,1.3],[.5,.5],[1.,1.]))
    for o in (Rectangle(0,0,1,1),Circle(.5,.5,.5)):
        np.testing.assert_allclose(_reference_distances(a,b,o),
            [segment_to_rect_distance(x,y,o) for x,y in zip(a,b)],atol=1e-12)
