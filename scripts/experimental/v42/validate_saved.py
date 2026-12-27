import numpy as np,sys,time,json
from src.instances import load_instance,environment_from_instance
from src.config import CRPRConfig
from src.validation import validate_trajectory
from src.fcl_backend import FCLOracle
from scripts.run_benchmark import _load_config
d=load_instance(sys.argv[1]);e=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
with np.load(sys.argv[2],allow_pickle=False) as z:
    assert str(z['instance_hash'])==d['instance_hash'];p=z['paths']
t=time.perf_counter();v=validate_trajectory(p,d['starts'],d['goals'],e,cfg);a=time.perf_counter()-t
t=time.perf_counter();oracle=FCLOracle(e,cfg.r_agent);o,pairs=oracle.feasible(p);b=time.perf_counter()-t
assert o and v['geometry_ok'] and v['kinematic_ok'] and v['endpoint_ok']
print(json.dumps({'validation_s':a,'fcl_s':b,'fcl_ok':bool(o),'colliding_pairs':len(pairs),**v,**oracle.metrics()}))
