import time
import numpy as np
import pytest

pytest.importorskip("fcl")

from src.fcl_backend import FCLOracle, fcl_version
from src.collision import swept_feasible, swept_pair_collision, swept_obstacle_collision
from src.environment import Environment
from src.geometry import Circle, Rectangle
from src.instances import make_instance, load_instance, environment_from_instance
from src.config import CRPRConfig
from src.cr_pr import CRPR
from scripts.run_benchmark import DEFAULT_CONFIG


def test_compiled_pinned_version():
    assert fcl_version() == "0.7.0.8"


def test_synchronized_crossing_not_independent_sweeps():
    env = Environment("test",10,10,[])
    oracle = FCLOracle(env,.1)
    a = np.array([[1.,2.],[5.,2.]])
    at_different_time = np.array([[2.,2.],[2.,6.]])
    at_same_time = np.array([[3.,1.],[3.,3.]])
    assert not oracle.pair_collision(a,at_different_time)
    assert oracle.pair_collision(a,at_same_time)
    assert oracle.queries > 0


@pytest.mark.parametrize("offset,expected", [(0.599, True),(.6,False),(.600001,False),
                                            (.5999999,True),(.6000001,False)])
def test_strict_tangency(offset, expected):
    oracle = FCLOracle(Environment("test",10,10,[]),.3)
    a = np.array([[1.,1.],[3.,1.]])
    b = np.array([[2.,1.+offset],[2.,1.+offset]])
    assert oracle.pair_collision(a,b) == expected


@pytest.mark.parametrize("obstacle",[Rectangle(2.,2.,3.,3.),Circle(2.5,2.5,.5)])
def test_static_obstacle_between_waypoints(obstacle):
    env = Environment("test",10,10,[obstacle])
    oracle = FCLOracle(env,.3)
    p = np.array([[1.,2.5],[4.,2.5]])
    assert oracle.obstacle_collision(p)
    p = np.array([[1.,3.3],[4.,3.3]])
    assert not oracle.obstacle_collision(p)
    p[:,1] -= .00001
    assert oracle.obstacle_collision(p)
    p = np.array([[2.5,2.5],[2.5,2.5]])
    assert oracle.obstacle_collision(p)


def test_random_differential():
    rng = np.random.default_rng(42)
    env = Environment("test",10,10,[Rectangle(2,2,3,4),Circle(6.,6.,.7)])
    oracle = FCLOracle(env,.3)
    for _ in range(300):
        paths=rng.uniform(.3,9.7,(2,5,2))
        assert oracle.pair_collision(*paths) == swept_pair_collision(paths,0,1,.3)
        for path in paths:
            assert oracle.obstacle_collision(path) == swept_obstacle_collision(path,env,.3)
    assert oracle.queries > 100


def test_cache_new_pair_and_static_obstacle():
    env = Environment("test",10,10,[Rectangle(4,4,5,5)])
    oracle = FCLOracle(env,.3)
    p = np.array([[[1.,1.],[1.,1.]], [[3.,1.],[3.,1.]], [[7.,7.],[7.,7.]]])
    assert oracle.feasible(p) == (True,set())
    before = oracle.queries
    assert oracle.feasible(p) == (True,set())
    assert oracle.queries == before and oracle.cache_hits >= 6
    p[2] = [[4.5,4.5],[4.5,4.5]]
    assert oracle.feasible(p) == (False,set())
    p[2] = [[1.4,1.],[1.4,1.]]
    assert oracle.feasible(p) == (False,{(0,2)})
    assert oracle.feasible(p) == swept_feasible(p,env,.3)


def test_deadline_and_invalid_geometry():
    env = Environment("test",10,10,[])
    oracle=FCLOracle(env,.3)
    assert oracle.feasible(np.array([[[.1,1.],[1.,1.]]])) == (False,set())
    oracle.deadline=time.perf_counter()-1
    with pytest.raises(TimeoutError):
        oracle.feasible(np.array([[[1.,1.],[1.,1.]]]))


def test_v39_map_and_frozen_circles(tmp_path):
    env = Environment.build("Office","v39_reconstruction")
    assert len(env.obstacles)==40 and all(isinstance(o,Circle) for o in env.obstacles)
    assert all(.3 <= o.radius <= .8 for o in env.obstacles)
    f=tmp_path/"office.npz"
    cfg={**DEFAULT_CONFIG,"map_profile":"v39_reconstruction"}
    make_instance(f,"Office",20,10000,cfg)
    case=load_instance(f)
    assert all(isinstance(o,Circle) for o in environment_from_instance(case).obstacles)
    assert len(case["circles"])==40
    case["circles"][0,2]+=.001
    np.savez(f,**case)
    with pytest.raises(ValueError,match="hash mismatch"):
        load_instance(f)


def test_planner_fcl_integration():
    env = Environment("test",10,10,[Rectangle(3.,4.,4.,5.)])
    cfg = CRPRConfig.from_mapping({**DEFAULT_CONFIG,"collision_backend":"fcl","timeout_s":5.})
    starts = np.array([[1.,1.],[1.,2.]])
    goals = np.array([[3.,1.],[3.,2.]])
    solver = CRPR(env,2,cfg,seed=0,instance_id=0,starts=starts,goals=goals)
    result = solver.run()
    assert result["success"] and result["native_geometry_ok"] and result["geometry_ok"]
    assert result["collision_backend"] == "fcl" and result["fcl_scans"] >= 1
    assert result["fcl_version"] == "0.7.0.8"


def test_pilot_and_formal_profiles_reporting():
    from scripts.fcl_reproduction import PROFILES, summarize
    maps, sizes, instances, seeds = PROFILES["full"]
    assert len(maps)*len(sizes)*len(instances)*len(seeds)==4800
    assert set(PROFILES["pilot"][2]).isdisjoint(instances)
    rows=[dict(collision_backend="fcl",env_name="Narrow",n_agents=20,
               instance_id=10000,success=False,strict_success=False,status="timeout",
               t_res_ms=5000,t_e2e_ms=5000)]
    result=summarize(rows).iloc[0]
    assert result.success_pct==0 and result.timeouts==1
    assert result.mean_success_t_res_ms is None
    assert result.v39_reported_success_pct==98.
