"""Independent fixed-route two-agent tick-state BFS. No CP-SAT constraints.
Resting index states can wait or start next edge; active stages must advance.
Used only to cross-check conditional fixed-geometry impossibility."""
from collections import deque
from pathlib import Path
import sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'))
from fragments import Piece,clash,piece
import itertools

def bfs_joint(xy,paths,cfg,stride,cap,deadline):
    tracks=[];ends=[];choices=[]
    # Index 0 = at start; progress indices represent elapsed motion ticks.
    # Each route's cumulative movement ticks identify fixed geometry states.
    for owner,route in enumerate(paths):
        actions=[piece(owner,xy,[u,v],[0,du],stride,cfg) for u,v,_,du in route]
        moves={};waits={};at=0
        if not actions:raise ValueError('nonmoving fixture not supported')
        for q in actions:
            for t in range(q.end):
                moves[at+t]=Piece(owner,q.ids,np.array([0,1]),np.ascontiguousarray(q.samples[t*stride:(t+1)*stride+1]))
            waits[at]=Piece(owner,q.ids[:1],np.array([0,1]),np.repeat(q.samples[:1],stride+1,axis=0));at+=q.end
        waits[at]=Piece(owner,actions[-1].ids[-1:],np.array([0,1]),np.repeat(actions[-1].samples[-1:],stride+1,axis=0))
        def opts(k,moves=moves,waits=waits):
            return ([(k+1,moves[k])] if k in moves else [])+([(k,waits[k])] if k in waits else [])
        choices.append(opts);ends.append(at)
    start=tuple(0 for _ in paths);Q=deque([(start,0)]);seen={start};checks=0;cached={}
    while Q:
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',states=len(seen),checks=checks)
        state,t=Q.popleft()
        if list(state)==ends:return dict(status='FEASIBLE',ticks=t,states=len(seen),checks=checks)
        if t>=cap:continue
        for branch in itertools.product(*(opts(k) for opts,k in zip(choices,state))):
            nxt=tuple(k for k,p in branch)
            if nxt in seen:continue
            ok=True
            for i,j in itertools.combinations(range(len(paths)),2):
                key=(i,j,state[i],nxt[i],state[j],nxt[j])
                if key not in cached:
                    checks+=1
                    # Independent NumPy fine relative-chord computation,
                    # not the native active_clash used by CP cut generation.
                    cached[key]=clash(branch[i][1],branch[j][1],stride,cfg)
                if cached[key]:ok=False;break
            if not ok:continue
            seen.add(nxt);Q.append((nxt,t+1))
    return dict(status='INFEASIBLE',states=len(seen),checks=checks)

def bfs_pair(xy,paths,cfg,stride,cap,deadline):
    assert len(paths)==2
    return bfs_joint(xy,paths,cfg,stride,cap,deadline)
