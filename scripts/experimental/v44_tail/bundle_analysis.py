"""Dependency-closed route-set relinking diagnostic.
Both parents must be strictly feasible before a feasibility-preservation claim.
The algorithm only swaps complete pre-certified trajectories from the two parents.
For infeasible parents the mixed-pair objective must still be evaluated and the
final independent validator remains mandatory. This is NOT a planning benchmark.
"""
from __future__ import annotations
import argparse, json, pathlib, time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from solver import lib,fp,ctypes,strict_certificate
lib.route_conflict.argtypes=[fp,ctypes.c_int,fp,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int]
lib.route_conflict.restype=ctypes.c_int

def dependencies(a,b,diameter,accel,dt,stride):
    """D[i,j] iff donor B_i collides with incumbent A_j.
    A switched set S is safe against cross-parent pairs iff no D edge leaves S.
    """
    a=[np.ascontiguousarray(x) for x in a];b=[np.ascontiguousarray(x) for x in b]
    n=len(a)
    if len(b)!=n:raise ValueError("Parent sizes differ")
    def hit(x,y):
        if np.any(x.max(0)+diameter<y.min(0)) or np.any(y.max(0)+diameter<x.min(0)):return 0
        return lib.route_conflict(x,len(x),y,len(y),diameter,accel,dt,stride)
    d=np.zeros((n,n),bool)
    for i in range(n):
        for j in range(n):
            if i!=j:d[i,j]=hit(b[i],a[j])
    return d

def component_schedule(d):
    """Sink SCC first; every prefix is outgoing-closed."""
    nlabels,labels=connected_components(csr_matrix(d),directed=True,connection='strong')
    remaining=set(range(nlabels));groups=[]
    while remaining:
        sink=min(c for c in remaining if not any(labels[j]!=c and labels[j] in remaining for i in np.flatnonzero(labels==c) for j in np.flatnonzero(d[i])))
        groups.append(np.flatnonzero(labels==sink));remaining.remove(sink)
    return groups

def pad(a):
    h=max(map(len,a))
    return np.stack([x[np.minimum(np.arange(h),len(x)-1)] for x in a])

def inspect(a,b,cfg):
    start=time.perf_counter();n=len(a)
    if n!=len(b) or not np.allclose([x[0] for x in a],[x[0] for x in b],rtol=0,atol=1e-9) or not np.allclose([x[-1] for x in a],[x[-1] for x in b],rtol=0,atol=1e-9):raise ValueError("parents differ in endpoints")
    if not all(strict_certificate(pad(p),cfg)['continuous_pair_certificate'] for p in (a,b)):
        raise ValueError('Parents are not pair-certified')
    diameter=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    d=dependencies(a,b,diameter,cfg.a_max,cfg.dt,round(.25/cfg.dt))
    groups=component_schedule(d)
    switched=np.zeros(n,bool);checks=[]
    for step,g in enumerate(groups):
        switched[g]=True
        assert not d[np.ix_(switched,~switched)].any()
        # Full pair certificate is independently checked for informative
        # moves, not merely asserted from the dependency matrix.
        mixed=pad([b[i] if switched[i] else a[i] for i in range(n)])
        checks.append(bool(strict_certificate(mixed,cfg)['continuous_pair_certificate']))
    changed=[i for i in range(n) if a[i].shape!=b[i].shape or not np.array_equal(a[i],b[i])]
    return dict(robots=n,changed_routes=len(changed),dependency_edges=int(d.sum()),blocked_single_swaps=int(np.count_nonzero(d.any(1))),blocked_among_changed=int(sum(bool(d[i].any()) for i in changed)),component_sizes=sorted([len(g) for g in groups],reverse=True),validated_prefixes=sum(checks),prefixes=len(checks),all_prefixes_certified=all(checks),wall_s=time.perf_counter()-start)

def main():
    from src.config import CRPRConfig
    from scripts.run_benchmark import _load_config
    import itertools
    ap=argparse.ArgumentParser();ap.add_argument('paths',type=pathlib.Path,nargs='+');args=ap.parse_args()
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    for p,q in itertools.combinations(args.paths,2):
        a,b=np.load(p),np.load(q)
        if str(a['instance_hash'])!=str(b['instance_hash']):continue
        def trimmed(z):
            off=z['primitive_offsets'];ticks=z['primitive_ticks'];stride=int(z['stride'])
            if bool(z['reverse']):raise ValueError('reverse parent unsupported')
            return [z['paths'][i,:int(ticks[off[i+1]-1])*stride+1] for i in range(len(off)-1)]
        result=inspect(trimmed(a),trimmed(b),cfg)
        print(json.dumps(dict(parent_a=p.name,parent_b=q.name,**result)),flush=True)
if __name__=='__main__':main()
