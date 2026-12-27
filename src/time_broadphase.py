"""Conservative synchronized time-block AABBs (segments, including endpoints)."""
from __future__ import annotations
import numpy as np

DEFAULT_BLOCK = 32

def time_block_bounds(paths: np.ndarray, block: int = DEFAULT_BLOCK):
    """Each block contains consecutive motion intervals, not just waypoints."""
    if block <= 0 or paths.ndim != 3 or paths.shape[1] < 2:
        raise ValueError("Invalid time block input")
    indices = np.arange(0, paths.shape[1]-1, block)
    a,b=paths[:,:-1],paths[:,1:]
    lo=np.minimum.reduceat(np.minimum(a,b),indices,axis=1)
    hi=np.maximum.reduceat(np.maximum(a,b),indices,axis=1)
    return lo,hi

def overlapping_blocks(lo,hi,i,margin):
    """Potential touching/penetrating blocks for agent i against all agents."""
    return np.all((hi[i][None]+margin>=lo)&(hi+margin>=lo[i][None]),axis=-1)

def block_segments(mask,n_segments,block=DEFAULT_BLOCK):
    return np.flatnonzero(np.repeat(mask,block)[:n_segments])
