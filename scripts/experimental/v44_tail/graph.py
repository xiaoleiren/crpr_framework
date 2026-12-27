"""Roadmap connectivity experiments. No change to physical geometry."""
from roadmap_probe import *
def enhanced_build(env,s,g,cfg,bin_s,spacing=.75,kind='standard'):
    if kind=='standard':return build(env,s,g,cfg,bin_s,spacing)
    r=cfg.r_agent;n=len(s)
    xs=np.arange(r,env.width-r+1e-9,spacing);ys=np.arange(r,env.height-r+1e-9,spacing)
    grid=np.stack(np.meshgrid(xs,ys,indexing='xy'),axis=-1).reshape(-1,2)
    valid=clearance(grid,grid,env,r);gid=np.full(len(grid),-1);gid[valid]=np.arange(np.sum(valid))+2*n
    nodes=np.concatenate([s,g,grid[valid]])
    if kind in ('detour','both'):
        # Extra waypoints on a ring around terminal discs. These are
        # search samples, not added obstacles or adjusted endpoints.
        angles=np.arange(8)*np.pi/4
        ring=g[:,None,:]+(2*r+.06)*np.stack([np.cos(angles),np.sin(angles)],axis=1)[None]
        ring=ring.reshape(-1,2)
        ring=ring[np.all(ring>=r,axis=1)&np.all(ring<=np.array(env.bounds)-r,axis=1)]
        ring=ring[clearance(ring,ring,env,r)]
        # Avoid near duplicate roadmap nodes, preserve endpoints.
        tree=cKDTree(nodes);dist,_=tree.query(ring)
        ring=ring[dist>.19]
        _,ix=np.unique(np.round(ring/.19).astype(int),axis=0,return_index=True)
        nodes=np.concatenate([nodes,ring[ix]])
    tree=cKDTree(nodes)
    pairs=[tree.query_pairs(spacing*3.05,output_type='ndarray'),np.stack([np.arange(n),np.arange(n)+n],axis=1)]
    if kind in ('long','both'):
        # Sparse long rectilinear/diagonal connections through open aisles.
        # Retain shorter edges so the planner can still stop/yield.
        table=gid.reshape(len(ys),len(xs))
        for a,b in [(1,0),(0,1),(1,1),(1,-1)]:
            for hop in [5,9]:
                dx=a*hop;dy=b*hop
                yy,xx=np.indices(table.shape);y2=yy+dy;x2=xx+dx
                mask=(y2>=0)&(y2<len(ys))&(x2>=0)&(x2<len(xs))&(table>=0)
                i=table[mask];j=table[y2[mask],x2[mask]];ok=j>=0
                pairs.append(np.stack([i[ok],j[ok]],axis=1))
    pairs=np.unique(np.sort(np.concatenate(pairs),axis=1),axis=0)
    pairs=pairs[clearance(nodes[pairs[:,0]],nodes[pairs[:,1]],env,r)]
    pairs=np.concatenate([pairs,pairs[:,::-1]]);pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
    length=np.linalg.norm(nodes[pairs[:,0]]-nodes[pairs[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(length*cfg.a_max));tr=v/cfg.a_max
    T=2*tr+np.divide(np.maximum(0,length-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    dur=np.maximum(1,np.ceil(T/bin_s-1e-12)).astype(np.int32)
    off=np.r_[0,np.cumsum(np.bincount(pairs[:,0],minlength=len(nodes)))].astype(np.int32)
    return np.ascontiguousarray(nodes),off,np.ascontiguousarray(pairs[:,1],dtype=np.int32),dur

def terminal_cut_load(graph,s,g,r,details=False):
    """Number of other static start-goal demands disconnected by a terminal
    occupied as a stationary disc. A graph diagnostic, not physical infeasibility."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    xy,off,nb,du=graph;n=len(s)
    src=np.repeat(np.arange(len(xy)),np.diff(off));a=xy[src];b=xy[nb];v=b-a;vv=np.sum(v*v,axis=1)
    out=np.zeros(2*n,dtype=int); matrix=np.zeros((2*n,n),bool)
    for i,p in enumerate(np.concatenate([s,g])):
        q=p-a;tt=np.clip(np.divide(np.sum(q*v,axis=1),vv,out=np.zeros_like(vv,dtype=float),where=vv>0),0,1)
        ok=np.sum((q-tt[:,None]*v)**2,axis=1)>=(2*r+1e-9)**2
        _,labels=connected_components(csr_matrix((np.ones(ok.sum()),(src[ok],nb[ok])),shape=(len(xy),len(xy))),directed=False)
        diff=labels[:n]!=labels[n:2*n]
        # Ignore demand whose endpoint is itself overlapped; such overlaps
        # are real temporal ordering constraints, measured separately.
        overlap=(np.linalg.norm(s-p,axis=1)<2*r)|(np.linalg.norm(g-p,axis=1)<2*r)
        diff[i%n]=False;diff[overlap]=False
        out[i]=diff.sum();matrix[i]=diff
    return matrix if details else (out[:n],out[n:])
