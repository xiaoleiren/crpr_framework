"""Shared physically valid four-neighbor lattice; no endpoint snapping."""
from __future__ import annotations
import numpy as np
from collections import deque
from src.geometry import Rectangle, Circle, signed_rect_distance, segment_to_rect_distance
from src.instances import obstacles_from_arrays

def lattice(data, disc_safe=True):
    """For non-swapping four-neighbor moves, minimum separation is h/sqrt(2).
    Choose map-only offset maximizing connected capacity before sampling tasks.
    """
    r,dt,v=float(data["radius"]),float(data["dt"]),float(data["v_max"])
    factor=np.sqrt(2) if disc_safe else 1.
    steps=max(1,int(np.ceil((factor*2*r+1e-8)/(dt*v))))
    h=steps*dt*v
    if not disc_safe:
        return (*_lattice_at(data,h,np.array([r,r])),h,steps)
    best=None; best_count=-1
    for fx in (0.,.25,.5,.75):
        for fy in (0.,.25,.5,.75):
            free,xy=_lattice_at(data,h,np.array([r+fx*h,r+fy*h]))
            count=len(component(free))
            if count>best_count: best,best_count=(free,xy),count
    return (*best,h,steps)

def _lattice_at(data,h,origin):
    r=float(data["radius"])
    dims=np.floor((np.asarray(data["bounds"])-r-origin)/h+1e-10).astype(int)+1
    if np.any(dims<=0): raise ValueError("Workspace too small")
    xy=np.stack(np.meshgrid(np.arange(dims[0])*h+origin[0],np.arange(dims[1])*h+origin[1]),axis=-1)
    free=np.ones(xy.shape[:2],dtype=bool)
    # Exact disc clearance at nodes, and exact minimum distance along axis-aligned edges.
    obstacles=obstacles_from_arrays(data)
    for box in obstacles:
        free &= signed_rect_distance(xy,box)>=r-1e-12
    remove=np.zeros_like(free)
    for axis in (0,1):
        a=np.take(xy,range(xy.shape[axis]-1),axis=axis)
        b=np.take(xy,range(1,xy.shape[axis]),axis=axis)
        valid=np.take(free,range(free.shape[axis]-1),axis=axis)&np.take(free,range(1,free.shape[axis]),axis=axis)
        low=np.minimum(a,b); high=np.maximum(a,b)
        for box in obstacles:
            if isinstance(box,Circle):
                lo=hi=box.center; extra=box.radius
            else:
                lo=np.array([box.xmin,box.ymin]); hi=np.array([box.xmax,box.ymax]); extra=0.
            delta=np.maximum(np.maximum(lo-high,low-hi),0)
            bad=valid&(np.linalg.norm(delta,axis=-1)<r+extra-1e-12)
            if axis==0: remove[:-1]|=bad; remove[1:]|=bad
            else: remove[:,:-1]|=bad; remove[:,1:]|=bad
    free &= ~remove
    return free,xy

def component(free):
    seen=set(); largest=[]
    for c in map(tuple,np.argwhere(free)):
        if c in seen: continue
        seen.add(c); q=deque([c]); comp=[]
        while q:
            a=q.popleft(); comp.append(a)
            for b in ((a[0]+1,a[1]),(a[0]-1,a[1]),(a[0],a[1]+1),(a[0],a[1]-1)):
                if 0<=b[0]<free.shape[0] and 0<=b[1]<free.shape[1] and free[b] and b not in seen:
                    q.append(b); seen.add(b)
        if len(comp)>len(largest): largest=comp
    return np.array(largest,dtype=int)

def lattice_endpoints(data,n,seed):
    free,xy,h,_=lattice(data)
    c=component(free)
    if len(c)<n: raise ValueError(f"Only {len(c)} cells in largest component for {n} agents")
    rng=np.random.default_rng(seed)
    s=c[rng.choice(len(c),n,replace=False)]
    for _ in range(1000):
        g=c[rng.choice(len(c),n,replace=False)]
        if np.all(np.any(s!=g,axis=1)):
            return xy[s[:,0],s[:,1]],xy[g[:,0],g[:,1]]
    raise ValueError("Cannot sample distinct paired endpoints")

def endpoint_indices(points,free,xy,h,r):
    rc=np.rint((points-xy[0,0])/h).astype(int)[:,::-1]
    if np.any(rc<0) or np.any(rc>=np.array(free.shape)):
        raise ValueError("Endpoint out of lattice")
    if not free[rc[:,0],rc[:,1]].all() or not np.allclose(xy[rc[:,0],rc[:,1]],points,rtol=0,atol=1e-8):
        raise ValueError("Endpoint not exact lattice node; use the lattice corpus, not snapping")
    if len(set(map(tuple,rc)))!=len(rc): raise ValueError("Duplicate endpoints")
    return rc

def write_grid(folder,data):
    free,xy,h,steps=lattice(data); r=float(data["radius"])
    s=endpoint_indices(data["starts"],free,xy,h,r)
    g=endpoint_indices(data["goals"],free,xy,h,r)
    height,width=free.shape
    m=folder/"case.map"; scen=folder/"case.scen"
    m.write_text(f"type octile\nheight {height}\nwidth {width}\nmap\n"+"\n".join("".join("." if a else "@" for a in row) for row in free)+"\n")
    lines=["version 1"]
    for (sy,sx),(gy,gx) in zip(s,g):
        lines.append(f"0\tcase.map\t{width}\t{height}\t{sx}\t{sy}\t{gx}\t{gy}\t{abs(sx-gx)+abs(sy-gy)}")
    scen.write_text("\n".join(lines)+"\n")
    return m,scen,free,xy,s,g,steps

def roadmap(data):
    free,xy,h,_=lattice(data,disc_safe=str(data.get("domain","continuous"))=="lattice")
    rc=np.argwhere(free); nodes=xy[free].tolist()
    ids={tuple(x):i for i,x in enumerate(rc)}
    edges=set()
    for (y,x),i in ids.items():
        for b in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if b in ids: edges.add((i,ids[b]))
    r=float(data["radius"]); rects=obstacles_from_arrays(data)
    original=np.array(nodes)
    def add(p):
        if np.any(p<r-1e-12) or np.any(p>np.asarray(data["bounds"])-r+1e-12) or any(
                signed_rect_distance(p,box)<r-1e-12 for box in rects):
            raise ValueError("Endpoint violates physical clearance")
        d=np.linalg.norm(original-p,axis=1)
        if len(d)==0: raise ValueError("Empty roadmap")
        if d.min()<1e-8: return int(d.argmin())
        i=len(nodes); nodes.append(p.tolist())
        # Exact endpoint connects to at most 8 nearest visible lattice nodes within 3h.
        count=0
        for j in np.argsort(d):
            if d[j]>3*h: break
            if all(segment_to_rect_distance(p,original[j],box)>=r-1e-12 for box in rects):
                edges.update(((i,int(j)),(int(j),i))); count+=1
                if count==8: break
        if not count: raise ValueError("Endpoint not connected to roadmap")
        return i
    starts=[add(p) for p in data["starts"]]; goals=[add(p) for p in data["goals"]]
    return np.asarray(nodes),sorted(edges),starts,goals,h
