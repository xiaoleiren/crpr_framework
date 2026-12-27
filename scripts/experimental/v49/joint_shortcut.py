"""Shorten a complete joint configuration path with certified direct chords.
Dynamic programming over the ordered configurations, no robot collision or
kinematic test is weakened. It does not search new configurations."""
import pathlib,ctypes,time
import numpy as np
from joint_schedule import minimum_ticks
from resources import clearance
HERE=pathlib.Path(__file__).parent
def shortcut(graph,states,cfg,env,deadline,maxskip=5):
    native=ctypes.CDLL(str(HERE/'joint_shortcut_kernel.so'))
    fn=native.joint_shortcut_safe;fp=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[fp,fp,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double];fn.restype=ctypes.c_int
    xy=graph[0];pts=xy[states];length=len(states)
    base=minimum_ticks(pts[:-1],pts[1:],cfg,1).max(1);dp=np.r_[0,np.cumsum(base)];parent=np.arange(length)-1;tested=0;accepted=0
    for j in range(2,length):
        dp[j]=min(dp[j],dp[j-1]+base[j-1])
        for i in range(max(0,j-maxskip),j-1):
            if time.perf_counter()>deadline:break
            ticks=int(minimum_ticks(pts[i],pts[j],cfg,1).max())
            if dp[i]+ticks>=dp[j]:continue
            tested+=1
            if not clearance(pts[i],pts[j],env,cfg.r_agent).all():continue
            if not fn(np.ascontiguousarray(pts[i]),np.ascontiguousarray(pts[j]),states.shape[1],ticks,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent):continue
            dp[j]=dp[i]+ticks;parent[j]=i;accepted+=1
        if dp[j-1]+base[j-1]<dp[j]:dp[j]=dp[j-1]+base[j-1];parent[j]=j-1
    ix=[length-1]
    while ix[-1]>0:ix.append(int(parent[ix[-1]]))
    ix=np.array(ix[::-1]);times=np.r_[0,np.cumsum(minimum_ticks(pts[ix[:-1]],pts[ix[1:]],cfg,1).max(1))].astype(np.int32)
    return states[ix],times,dict(original_ticks=int(base.sum()),shortcut_ticks=int(times[-1]),tested=tested,accepted=accepted)
