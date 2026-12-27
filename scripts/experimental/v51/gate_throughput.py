"""Isolated same-direction portal transit diagnostics. Only simultaneous
active motion segments are compared: arrivals into/queues at staging points
are not included. It is not a whole-instance schedule or upper bound."""
import pathlib,argparse,json,math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from light_support import *
from light_support import _load_config
from resources import corridors,clearance

def transit_pair_ok(a,b,lag,stride,cfg):
    # a launches at 0 and b at lag; absent before/after their active segment.
    shift=lag*stride;k=min(len(a)-shift,len(b))
    if k<=0:return True
    x=a[shift:shift+k]-b[:k];r=2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+1e-9
    if k==1:return bool(np.linalg.norm(x[0])>r)
    v=x[1:]-x[:-1];vv=np.sum(v*v,axis=1)
    t=np.clip(np.divide(-np.sum(x[:-1]*v,axis=1),vv,out=np.zeros(len(v)),where=vv>0),0,1)
    return bool(np.all(np.sum((x[:-1]+t[:,None]*v)**2,axis=1)>r*r))

def stream_headway(paths,stride,cfg):
    # Repeat 1 or 2 tracks indefinitely during the interior transit.
    # Check every overlapping pair per periodic cycle, not only adjacent.
    m=len(paths);maxlen=max(len(p) for p in paths)
    for gap in range(1,1+math.ceil(maxlen/stride)):
        if all(transit_pair_ok(paths[i],paths[(i+j)%m],gap*j,stride,cfg) for i in range(m) for j in range(1,1+math.ceil(maxlen/(gap*stride)))):
            return gap
    return None

def local_tracks(env,q,l,h,yl,yh,cfg,stride,bs):
    # Strict static clearance, two nearby tracks are NOT separate collision-
    # free lanes. Staggered timing must still be pair-certified.
    centers=[(yl+yh)/2,yl+.025,yh-.025]
    result=[]
    for y in centers:
        a=np.zeros((2,2));a[:,q]=[l-1.5,h+1.5];a[:,1-q]=y
        if np.any(a<cfg.r_agent) or np.any(a>np.array(env.bounds)-cfg.r_agent):return None
        if not clearance(a[:1],a[1:],env,cfg.r_agent)[0]:return None
        L=np.linalg.norm(a[1]-a[0]);v=min(cfg.v_max,math.sqrt(L*cfg.a_max));T=2*v/cfg.a_max+max(0,L-v*v/cfg.a_max)/v
        du=int(math.ceil(T/bs-1e-12));result.append((a,du,expand(a,np.array([0,1]),np.array([0,du]),stride,cfg)))
    return result

def add_tracks(graph,env,cfg,stride,staggered=True):
    from scipy.spatial import cKDTree
    bs=stride*cfg.dt;xy,off,nb,du=graph;points=[];new=[]
    for q,l,h,yl,yh in corridors(env,cfg.r_agent):
        tracks=local_tracks(env,q,l,h,yl,yh,cfg,stride,bs)
        if tracks:
            for a,_,_ in tracks[1:] if staggered else tracks[:1]:
                new.append((len(xy)+len(points),len(xy)+len(points)+1));points.extend(a)
    if not points:return graph
    xy=np.ascontiguousarray(np.concatenate([xy,np.asarray(points)]))
    src=np.repeat(np.arange(len(off)-1),np.diff(off));pairs=[np.stack([src,nb],axis=1),np.asarray(new)]
    tree=cKDTree(xy)
    for u in range(len(off)-1,len(xy)):
        ix=tree.query_ball_point(xy[u],2.2875)
        pairs.append(np.asarray([(u,j) for j in ix if j!=u],np.int32).reshape(-1,2))
    p=np.unique(np.sort(np.concatenate(pairs),axis=1),axis=0);p=p[clearance(xy[p[:,0]],xy[p[:,1]],env,cfg.r_agent)]
    p=np.concatenate([p,p[:,::-1]]);p=p[np.lexsort((p[:,1],p[:,0]))];L=np.linalg.norm(xy[p[:,0]]-xy[p[:,1]],axis=1)
    v=np.minimum(cfg.v_max,np.sqrt(L*cfg.a_max));T=2*v/cfg.a_max+np.divide(np.maximum(0,L-v*v/cfg.a_max),v,out=np.zeros_like(v),where=v>0)
    return xy,np.r_[0,np.cumsum(np.bincount(p[:,0],minlength=len(xy)))].astype(np.int32),np.ascontiguousarray(p[:,1],dtype=np.int32),np.maximum(1,np.ceil(T/bs-1e-12)).astype(np.int32)

def probe(file):
    d=load_instance(file);env=environment_from_instance(d);s,g=d['starts'],d['goals'];cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=stride*cfg.dt
    out=[]
    for q,l,h,yl,yh in corridors(env,cfg.r_agent):
        tracks=local_tracks(env,q,l,h,yl,yh,cfg,stride,bs)
        if tracks is None:continue
        row=dict(axis=q,span=[l,h],lateral=[yl,yh],tracks=[a.tolist() for a,_,_ in tracks],crossing_counts=[int(np.sum((s[:,q]<(l+h)/2)&(g[:,q]>(l+h)/2))),int(np.sum((s[:,q]>(l+h)/2)&(g[:,q]<(l+h)/2)))])
        for kind in ('lanes','express'):
            gr=enhanced_build(env,s,g,cfg,bs,.75,'lanes') if kind=='lanes' else express_graph(env,s,g,cfg,bs)[0]
            xy,off,nb,du=gr;mid=(yl+yh)/2;st=tracks[0][0][0];go=tracks[0][0][1]
            # Prefer nodes on centreline, nearest staging positions.
            eligible=np.flatnonzero((abs(xy[:,1-q]-mid)<.09)&(np.arange(len(xy))>=2*len(s)))
            if len(eligible)==0:eligible=np.arange(2*len(s),len(xy))
            a=int(eligible[np.argmin(np.linalg.norm(xy[eligible]-st,axis=1))]);b=int(eligible[np.argmin(np.linalg.norm(xy[eligible]-go,axis=1))])
            dist,pred=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),indices=a,return_predecessors=True)
            ids=[b]
            while ids[-1]!=a and pred[ids[-1]]>=0:ids.append(int(pred[ids[-1]]))
            if ids[-1]!=a:continue
            ids=np.array(ids[::-1]);ticks=[0]
            for u,v in zip(ids[:-1],ids[1:]):
                ix=np.flatnonzero(nb[off[u]:off[u+1]]==v)[0]+off[u];ticks.append(ticks[-1]+int(du[ix]))
            p=expand(xy,ids,np.asarray(ticks),stride,cfg)
            row[kind]=dict(points=xy[ids].tolist(),duration_s=ticks[-1]*bs,headway_s=stream_headway([p],stride,cfg)*bs)
        row['long_center']=dict(duration_s=tracks[0][1]*bs,headway_s=stream_headway([tracks[0][2]],stride,cfg)*bs)
        row['staggered']=dict(duration_s=tracks[1][1]*bs,headway_s=stream_headway([tracks[1][2],tracks[2][2]],stride,cfg)*bs)
        out.append(row)
    return dict(instance=pathlib.Path(file).stem,gates=out,limitations='interior active transit only; no waiting/arrival/departure queues; not a capacity upper bound')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('--out',type=pathlib.Path);a=p.parse_args();r=probe(a.file);s=json.dumps(r,indent=2)
    if a.out:a.out.write_text(s)
    print(s)
