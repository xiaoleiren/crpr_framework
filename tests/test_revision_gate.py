"""Standalone unittest gates (also discoverable by pytest)."""
import unittest
import numpy as np
from src.geometry import Rectangle, rect_escape, signed_rect_distance, swept_rect_distances, segment_to_rect_distance
from src.collision import swept_feasible, swept_pair_collision, CollisionCache, candidate_pairs_from_broadphase
from src.environment import Environment
from src.objective import compute_phi
from src.validation import validate_trajectory
from src.config import CRPRConfig
from scripts.run_benchmark import DEFAULT_CONFIG, _run_single
from src.cr_pr import CRPR

class RevisionGate(unittest.TestCase):
    def test_interior(self):
        r=Rectangle(1,1,5,5)
        self.assertEqual(signed_rect_distance(np.array([3.,3.]),r),-2.)
        d,n=rect_escape(np.array([1.1,3.]),r)
        self.assertLess(d,0)
        np.testing.assert_allclose(n,[-1,0])
        env=Environment('test',10,10,[r])
        deep=np.array([[[3.,3.],[3.,3.]]])
        shallow=np.array([[[1.1,3.],[1.1,3.]]])
        self.assertGreater(compute_phi(deep,env,.3,.1),compute_phi(shallow,env,.3,.1))

    def test_synchronization(self):
        p=np.array([[[1.,2],[5,2]],[[2.,2],[2,6]]])
        self.assertFalse(swept_pair_collision(p,0,1,.1))
        p[1]=[[3.,1],[3,3]]
        self.assertTrue(swept_pair_collision(p,0,1,.1))

    def test_cross_cell_and_stale_cache(self):
        env=Environment('test',20,20,[])
        p=np.array([[[.59,1],[.59,1]],[[.61,1],[.61,1]],[[10.,10],[10,10]]])
        self.assertIn((0,1),candidate_pairs_from_broadphase(p,.3))
        ok,pairs=swept_feasible(p,env,.3,CollisionCache({(1,2)},10,1))
        self.assertFalse(ok)
        self.assertIn((0,1),pairs)

    def test_rectangle_reference(self):
        rng=np.random.default_rng(7)
        rect=Rectangle(1,2,3,4)
        for p in [rng.uniform(-2,7,(500,2)), np.array([[1.,2],[1,2],[2,3],[6,0],[6,6]])]:
            exact=np.array([segment_to_rect_distance(a,b,rect) for a,b in zip(p[:-1],p[1:])])
            np.testing.assert_allclose(swept_rect_distances(p,rect),exact,atol=1e-8)

    def test_boundary_no_double_radius(self):
        env=Environment('test',10,10,[])
        p=np.array([[[.32,1],[.32,1]]])
        self.assertEqual(compute_phi(p,env,.3,.1),0.)

    def test_residuals_and_invalid_shape(self):
        cfg=CRPRConfig.from_mapping(DEFAULT_CONFIG)
        env=Environment('test',10,10,[])
        p=np.array([[[1.,1],[3,1],[3,1]]])
        r=validate_trajectory(p,p[:,0],p[:,-1],env,cfg)
        self.assertTrue(r['geometry_ok'])
        self.assertFalse(r['kinematic_ok'])
        self.assertGreater(r['max_speed_excess_m_s'],0)
        self.assertGreater(r['max_acc_excess_m_s2'],0)
        p[0,1]=np.nan
        self.assertFalse(validate_trajectory(p,p[:,0],p[:,-1],env,cfg)['valid_output'])

    def test_instance_seed_and_warm_start(self):
        cfg=CRPRConfig.from_mapping({**DEFAULT_CONFIG,'timeout_s':3})
        env=Environment.build('Narrow')
        a=CRPR(env,2,cfg,seed=0,instance_id=1)
        b=CRPR(env,2,cfg,seed=1,instance_id=1)
        c=CRPR(env,2,cfg,seed=0,instance_id=2)
        np.testing.assert_array_equal(a.starts,b.starts)
        np.testing.assert_array_equal(a.goals,b.goals)
        self.assertFalse(np.array_equal(a.starts,c.starts))

    def test_timeout_never_success(self):
        r=_run_single('Narrow',2,1,0,{**DEFAULT_CONFIG,'timeout_s':1e-8})
        self.assertFalse(r['success'])
        self.assertEqual(r['status'],'timeout')

if __name__=='__main__':
    unittest.main()
