"""Roadmap connectivity experiments. No change to physical geometry."""
from roadmap_probe import *
def enhanced_build(env,s,g,cfg,bin_s,spacing=.75,kind='standard'):
    if kind=='standard':return build(env,s,g,cfg,bin_s,spacing)
    r=cfg.r_agent;n=len(s)
    xs=np.arange(r,env.width-r+1e-9,spacing);ys=np.arange(r,env.height-r+1e-9,spacing)
    grid=np.stack(np.meshgrid(xs,ys,indexing='xy'),axis=-1).reshape(-1,2)
    valid=clearance(grid,grid,env,r);gid=np.full(len(grid),-1);gid[valid]=np.arange(np.sum(valid))+2*n
    nodes=np.concatenate([s,g,grid[valid]])
    lane_lines=[]
    if kind in ('lanes','lane_long'):
        # Medial axis / capacity-aware sampling: add legal longitudinal lane
        # centerlines to narrow aisles, including approach/exit staging.
        # This changes graph support only, never geometry, radius or endpoints.
        lane=[]
        rect=[o for o in env.obstacles if not isinstance(o,Circle)]
        for axis in (0,1):
            # Pair parallel facing obstacle sides having positive overlap.
            def span(o,dim):
                return (o.xmin,o.xmax) if dim==0 else (o.ymin,o.ymax)
            for a in rect:
                for b in rect:
                    al,ah=span(a,axis);bl,bh=span(b,axis);gap=bl-ah
                    if not (2*r+1e-6<gap<=2.1):continue
                    c0,c1=span(a,1-axis);d0,d1=span(b,1-axis)
                    L=max(c0,d0);H=min(c1,d1)
                    if H-L<=.5:continue
                    lo=ah+r+.025;hi=bl-r-.025
                    cross=[(lo+hi)/2]
                    # Distinct lanes only if there is robust capacity for two
                    # opposing discs. No invented second lane in 1.2m corridor.
                    if hi-lo>2*r+.015:cross=[lo,hi]
                    along=np.arange(max(r,L-1.),min(env.bounds[1-axis]-r,H+1.)+1e-9,.75)
                    along=np.unique(np.r_[along,L,H])
                    for x in cross:
                        line=[(x,y) if axis==0 else (y,x) for y in along];lane.extend(line);lane_lines.append(np.asarray(line))
        if lane:
            lane=np.unique(np.asarray(lane),axis=0)
            lane=lane[np.all(lane>=r,1)&np.all(lane<=np.array(env.bounds)-r,1)]
            lane=lane[clearance(lane,lane,env,r)]
            # Graph sampling only: preserve exact capacity lane centers even
            # when graph already has an adjacent node.
            dist,_=cKDTree(nodes).query(lane)
            nodes=np.concatenate([nodes,lane[dist>.08]])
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
    if kind=='lane_long':
        # Long collinear movements along explicitly sampled lanes. Retain
        # rest-to-rest profiles and every original short edge.
        for line in lane_lines:
            dd,ind=tree.query(line)
            for hop in (4,8,12):
                if len(ind)<=hop:continue
                a,b=ind[:-hop],ind[hop:]
                ok=(dd[:-hop]<.08)&(dd[hop:]<.08)&(a!=b)
                if ok.any():pairs.append(np.stack([a[ok],b[ok]],axis=1))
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

def flow_guidance(graph,env,cfg,bias):
    """Reverse-direction weighted durations used ONLY in queue guidance.
    Real durations and reachability constraints remain unmodified."""
    xy,off,nb,du=graph;src=np.repeat(np.arange(len(xy)),np.diff(off));a=xy[src];b=xy[nb];mid=(a+b)/2;delta=b-a
    cost=du.astype(float)
    rect=[o for o in env.obstacles if not isinstance(o,Circle)];r=cfg.r_agent
    def span(o,dim):return (o.xmin,o.xmax) if dim==0 else (o.ymin,o.ymax)
    chosen=np.zeros(len(du),bool)
    for axis in (0,1):
        for x in rect:
            for y in rect:
                _,h=span(x,axis);l,_=span(y,axis);gap=l-h
                if not (4*r+.065<gap<=2.1):continue
                L=max(span(x,1-axis)[0],span(y,1-axis)[0]);H=min(span(x,1-axis)[1],span(y,1-axis)[1])
                if H-L<.5:continue
                center=(h+l)/2;clear=gap/2-r
                # Reverse direction because Dijkstra propagates from goal.
                direction=-delta[:,1-axis]
                bad=(mid[:,axis]-center)*direction>0.0
                interior=(np.abs(mid[:,axis]-center)<=clear+.01)&(mid[:,1-axis]>=L)&(mid[:,1-axis]<=H)
                longitudinal=np.abs(delta[:,1-axis])>1.2*np.abs(delta[:,axis])
                chosen|=(bad&interior&longitudinal)
    cost[chosen]*=(1+bias)
    return np.ceil(cost-1e-10).astype(np.int32),int(chosen.sum())
