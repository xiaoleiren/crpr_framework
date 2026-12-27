import numpy as np
from src.geometry import synchronized_distances
from src.swept_repair import pure_swept_repulsion

def test_pure_sweep_with_waypoints_clear_and_bounded_velocity():
    # Each agent moves only 0.006 m in a 0.01s interval (0.6 m/s).
    paths=np.array([[[-.003,.59999],[.003,.59999]],[[.003,0.],[-.003,0.]]])
    assert np.all(np.linalg.norm(paths[0]-paths[1],axis=-1)>.6)
    old=synchronized_distances(*paths)[0]; assert old<.6
    f=pure_swept_repulsion(paths[0],paths,0,.3)
    assert np.all(f[:,1]>0) and np.isfinite(f).all()
    assert synchronized_distances(paths[0]+.0001*f,paths[1])[0]>.6
    assert np.allclose(f,-pure_swept_repulsion(paths[1],paths,1,.3))

def test_crossing_exact_coincidence_uses_perpendicular():
    paths=np.array([[[-1.,0.],[1.,0.]],[[1.,0.],[-1.,0.]]])
    f=pure_swept_repulsion(paths[0],paths,0,.3)
    assert np.isfinite(f).all() and np.linalg.norm(f)>0
    assert np.allclose(f,-pure_swept_repulsion(paths[1],paths,1,.3))
    assert synchronized_distances(paths[0]+f,paths[1])[0]>0

def test_no_double_count_or_false_positive_when_waypoint_collides():
    paths=np.array([[[0.,0.],[1.,0.]],[[.4,0.],[.4,0.]]])
    assert not np.any(pure_swept_repulsion(paths[0],paths,0,.3))
    paths=np.array([[[0.,.6],[1.,.6]],[[0.,0.],[1.,0.]]])
    assert not np.any(pure_swept_repulsion(paths[0],paths,0,.3))

def test_deferred_check_never_claims_global_feasibility(monkeypatch):
    from dataclasses import replace
    from src.config import CRPRConfig
    from src.environment import Environment
    from scripts.run_benchmark import _load_config
    from src import repair_operator
    cfg=replace(CRPRConfig.from_mapping(_load_config('config_v41.yaml')),
                repair_defer_global_check=True,repair_best_pass=True,K=1)
    p=np.array([[[1.,1.],[1.005,1.],[1.01,1.]]])
    env=Environment('test',4.,4.,[])
    def forbidden(*args,**kwargs):raise AssertionError('global check inside local ranking')
    monkeypatch.setattr(repair_operator,'swept_feasible',forbidden)
    result=repair_operator.repair_l_beta(p[0],p,0,p[:,-1],env,cfg)
    assert result.trajectory is not None and not result.feasible
