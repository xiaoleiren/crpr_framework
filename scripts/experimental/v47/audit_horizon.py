"""Independent horizon and trajectory audit. Nothing here changes timed success."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from src.instances import load_instance, environment_from_instance
from src.config import CRPRConfig
from scripts.run_benchmark import _load_config

def horizon_check(instance, trajectory):
    cfg = CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    d = load_instance(instance)
    env = environment_from_instance(d)
    stride = round(.25 / cfg.dt)
    cap = math.ceil((2 * np.linalg.norm(env.bounds) / cfg.v_max + 10) / (stride * cfg.dt)) * stride
    with np.load(trajectory, allow_pickle=False) as z:
        tick = int(np.max(z['primitive_ticks'])) * int(z['stride'])
        # All horizons measured from t=0; the final sample is inclusive.
        sample_tick = int(z['paths'].shape[1] - 1)
        match = str(z['instance_hash']) == d['instance_hash']
        dt_match = abs(float(z['dt']) - cfg.dt) < 1e-12
    return dict(instance_hash=d['instance_hash'], primitive_end_tick=tick, sample_end_tick=sample_tick,
                cap_fine_ticks=cap, horizon_pass=bool(match and dt_match and 0 <= tick <= sample_tick <= cap))

def independent_audit(instance, trajectory):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'v43'))
    from audit import audit
    h = horizon_check(instance, trajectory)
    a = audit(instance, trajectory)
    return {**a, **h, 'strict_audit_pass': bool(a['audit_pass'] and h['horizon_pass'])}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('instance'); p.add_argument('trajectory')
    a = p.parse_args()
    print(json.dumps(independent_audit(a.instance, a.trajectory)))
