import numpy as np
from src.geometry import synchronized_distances
from src.time_broadphase import time_block_bounds,overlapping_blocks,block_segments

def test_time_blocks_never_exclude_actual_swept_hit():
    rng=np.random.default_rng(347)
    for size in [2,17,32,33,34,65,99]:
        p=rng.normal(size=(12,size,2)).cumsum(axis=1)
        lo,hi=time_block_bounds(p)
        for i in range(len(p)):
            mask=overlapping_blocks(lo,hi,i,.6)
            for j in range(i+1,len(p)):
                ix=block_segments(mask[j],size-1)
                hits=np.flatnonzero(synchronized_distances(p[i],p[j])<.6)
                assert set(hits).issubset(set(ix))

def test_hit_at_block_boundary_is_not_lost():
    p=np.full((2,65,2),10.,dtype=float)
    p[0,:,0]=0.
    p[1,32,0]=0.
    lo,hi=time_block_bounds(p)
    ix=block_segments(overlapping_blocks(lo,hi,0,.6)[1],64)
    assert 31 in ix and 32 in ix
