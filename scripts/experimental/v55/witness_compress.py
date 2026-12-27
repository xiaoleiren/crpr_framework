"""V55 all-present witness construction and transactional route LNS.
No goal reassignment, graph modification, or geometry relaxation. A long
witness is diagnostic only; success additionally requires the original H.
"""
from __future__ import annotations
import argparse,sys,time,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import Route,Pool,native_plan,expand,reverse_graph,ReverseReservationCache,validate_save

class SerialWitness:
    """Construct a sequence of collision-free static-configuration moves.
    Nonmoving robots, including completed ones, remain physical discs.
    Parking moves may displace a completed owner; only the final configuration
    counts. Search is heuristic, with no completeness claim."""
    def __init__(self,g,n,cfg,order,seed):
        self.g=g;self.n=n;self.rng=np.random.default_rng(seed);self.order=order
        xy,off,nb,du=g;self.src=np.repeat(np.arange(len(xy)),np.diff(off));self.du=du
        a=xy[self.src];v=xy[nb]-a;vv=np.sum(v*v,axis=1)
        rr=(2*cfg.r_agent+cfg.a_max*cfg.dt**2/4+2e-9)**2
        self.contact=np.empty((len(du),len(xy)),bool)
        for k in range(0,len(du),512):
            z=slice(k,k+512);w=xy[None]-a[z,None];dot=np.sum(w*v[z,None],axis=-1);p=np.clip(np.divide(dot,vv[z,None],out=np.zeros_like(dot),where=vv[z,None]>0),0,1)
            self.contact[z]=np.sum((w-p[...,None]*v[z,None])**2,axis=-1)<rr
        self.h=dijkstra(csr_matrix((du,nb,off),shape=(len(xy),len(xy))),indices=np.arange(n,2*n))
        self.nd=np.sum((xy[:,None]-xy[None,:])**2,axis=-1)<rr
        self.duration={(int(u),int(v)):int(t) for u,v,t in zip(self.src,nb,du)}
        self.edge_index={(int(u),int(v)):k for k,(u,v) in enumerate(zip(self.src,nb))}
    def reachable(self,i,pos,load):
        xy,off,nb,du=self.g;free=(load-self.contact[:,pos[i]].astype(np.int16))==0
        mat=csr_matrix((du[free],(self.src[free],nb[free])),shape=(len(xy),len(xy)))
        return dijkstra(mat,indices=int(pos[i]),return_predecessors=True)
    def build(self,deadline,max_actions=800):
        n=self.n;pos=np.arange(n,dtype=np.int32);load=self.contact[:,pos].sum(axis=1,dtype=np.int16);moves=[];vis={};best=0;stall=0;focus=None;focus_age=0
        def apply(i,v,pred):
            dest=int(v);start=int(pos[i]);chain=[dest]
            while chain[-1]!=start:
                y=int(pred[chain[-1]])
                if y<0:raise ValueError('broken predecessor')
                chain.append(y)
            chain=np.array(chain[::-1],np.int32);ticks=np.r_[0,np.cumsum([self.duration[int(u),int(v)] for u,v in zip(chain[:-1],chain[1:])])].astype(np.int32)
            assert len(chain)>1 and all((load-self.contact[:,start].astype(np.int16))[np.flatnonzero((self.src==u)&(self.g[2]==v))[0]]==0 for u,v in zip(chain[:-1],chain[1:]))
            load[:]+=self.contact[:,dest].astype(np.int16)-self.contact[:,start].astype(np.int16);pos[i]=dest;moves.append((int(i),chain,ticks))
        for it in range(max_actions):
            if time.perf_counter()>=deadline:break
            done=pos==np.arange(n,2*n);num=int(done.sum())
            if num==n:return moves,dict(status='COMPLETE',actions=len(moves),best_at_goal=n)
            if num>best:best=num;stall=0
            else:stall+=1
            # Avoid revisiting exactly the same configuration; on stalls
            # consider temporary parking of targets as well as unfinished agents.
            key=tuple(pos);vis[key]=vis.get(key,0)+1
            if focus is not None:
                focus_age+=1
                if done[focus] or focus_age>18:focus=None;focus_age=0
            candidates=[];reachable={}
            for i in self.order:
                if done[i] or focus is not None and i!=focus:continue
                dist,pred=self.reachable(i,pos,load);reachable[i]=(dist,pred)
                if np.isfinite(dist[i+n]):
                    new=pos.copy();new[i]=i+n
                    if tuple(new) not in vis:candidates.append((i,dist[i+n],pred))
            if candidates:
                # Longer available demands first, with mild tie randomization.
                i,_,pred=max(candidates,key=lambda r:self.h[r[0],pos[r[0]]]+self.rng.uniform(0,12))
                apply(i,i+n,pred);focus=None;focus_age=0;continue
            # Stalled: choose an admissible one-owner parking displacement.
            # Score by static goal progress, occupancy release of blocked
            # endpoints, and clearance of useful roadmap edges (not a cut).
            pending=np.flatnonzero(~done);target=np.array([i+n for i in pending]);old_score=self.h[np.arange(n),pos]
            choices=[]
            # Find a low-obstruction spatial route for a stuck owner. A
            # displaced blocker must actually clear that route's swept tube.
            # This is guidance only; all moves still checked against others.
            for anchor in ([focus] if focus is not None else self.rng.permutation(pending)[:min(len(pending),12)]):
                anchor=int(anchor);cost=self.du+120*(load-self.contact[:,pos[anchor]].astype(np.int16))
                dist,pred=dijkstra(csr_matrix((cost,self.g[2],self.g[1]),shape=(len(self.g[0]),len(self.g[0]))),indices=int(pos[anchor]),return_predecessors=True)
                if not np.isfinite(dist[anchor+n]):continue
                edges=[];u=anchor+n
                while u!=pos[anchor]:
                    v=int(pred[u]);edges.append(self.edge_index[v,u]);u=v
                blocked=np.any(self.contact[edges],axis=0);owners=np.flatnonzero(blocked[pos]&(np.arange(n)!=anchor))
                if not len(owners):continue
                for i in owners:
                    if i not in reachable:reachable[i]=self.reachable(i,pos,load)
                    dd,pp=reachable[i];ds=np.flatnonzero(np.isfinite(dd)&(dd>0)&~blocked)
                    if not len(ds):continue
                    vals=55./len(owners)+(old_score[i]-self.h[i,ds])*.18-dd[ds]*.12-done[i]*5
                    vals+=(self.contact[:,pos[i]].sum()-self.contact[:,ds].sum(0))*.008
                    vals+=self.rng.uniform(0,3,len(ds))
                    for j in np.argsort(-vals)[:3]:
                        v=ds[j];new=pos.copy();new[i]=v
                        if tuple(new) not in vis:choices.append((float(vals[j]),int(i),int(v),pp,anchor))
            if not choices or stall%11==10:
                for i in self.rng.permutation(n):
                    if i not in reachable:reachable[i]=self.reachable(i,pos,load)
                    dist,pred=reachable[i];ds=np.flatnonzero(np.isfinite(dist)&(dist>0))
                    if not len(ds):continue
                    release=(self.nd[pos[i],target][None,:]&~self.nd[ds[:,None],target[None,:]]).sum(1)
                    occupy=(~self.nd[pos[i],target][None,:]&self.nd[ds[:,None],target[None,:]]).sum(1)
                    vals=(old_score[i]-self.h[i,ds])*.12+(release-occupy)*12-dist[ds]*.07-self.rng.uniform(0,3,len(ds))-done[i]*4
                    vals+=(self.contact[:,pos[i]].sum()-self.contact[:,ds].sum(0))*.012
                    for j in np.argsort(-vals)[:6]:
                        v=ds[j];new=pos.copy();new[i]=v
                        if tuple(new) not in vis:choices.append((float(vals[j]),int(i),int(v),pred,None))
            if not choices:break
            choices.sort(key=lambda z:-z[0]);j=int(self.rng.integers(min(len(choices),1+stall//15+3)));_,i,v,pred,anchor=choices[j];apply(i,v,pred)
            if anchor is not None and anchor!=focus:focus=anchor;focus_age=0
        return None,dict(status='RESTRICTED_SEARCH_EXHAUSTED',actions=len(moves),best_at_goal=best,current_at_goal=int(np.sum(pos==np.arange(n,2*n))))

def make_route(xy,ids,ticks,stride,cfg):
    ids=np.asarray(ids,np.int32);ticks=np.asarray(ticks,np.int32)
    return Route(ids,ticks,expand(xy,ids,ticks,stride,cfg))

def pack_moves(g,n,cfg,stride,moves,deadline,pack=True):
    """Insert serial-safe move blocks earlier against all already scheduled
    trajectories, including infinite stationary tails. No fixed geometry CP.
    The serial order supplies a safe fallback; every insertion is certified."""
    xy=g[0];pair=Pool(n,cfg,stride);routes={i:make_route(xy,[i],[0],stride,cfg) for i in range(n)};clock=0
    for i,ids,ticks in moves:
        p=routes[i];last=int(p.ticks[-1]);assert p.ids[-1]==ids[0]
        block=expand(xy,ids,ticks,stride,cfg)
        # Existing prefix remains safe. Check the candidate's suffix from
        # departure with reservations sliced at that exact time; include
        # stationary endpoints and all future reservation motion.
        if pack:
            candidates=[j for j in routes if j!=i]
            start=last
            for t in range(last,clock+1):
                if time.perf_counter()>=deadline:raise TimeoutError('packing deadline')
                a=t*stride
                test=Route(ids,ticks,block)
                if all(not pair.conflict(test,Route(routes[j].ids,routes[j].ticks,routes[j].samples[min(a,len(routes[j].samples)-1):])) for j in candidates):
                    start=t;break
            else:raise RuntimeError('serial packing fallback not safe')
        else:start=clock
        ni=np.r_[p.ids,([p.ids[-1]] if start>last else []),ids[1:]];nt=np.r_[p.ticks,([start] if start>last else []),ticks[1:]+start]
        routes[i]=make_route(xy,ni,nt,stride,cfg);clock=max(clock,int(nt[-1]))
    assert all(routes[i].ids[-1]==i+n for i in routes)
    assert not any(pair.conflict(routes[i],routes[j]) for i in routes for j in range(i))
    return routes

def score(routes):
    ticks=[int(p.ticks[-1]) for p in routes.values()];return max(ticks),sum(ticks)

def save_raw(routes,g,d,cfg,stride,path):
    from roadmap_probe import pad
    n=len(routes);tmp=Path(str(path)+'.tmp.npz');np.savez_compressed(tmp,paths=pad([routes[i].samples for i in range(n)]),instance_hash=d['instance_hash'],dt=cfg.dt,nodes=g[0],primitive_offsets=np.r_[0,np.cumsum([len(routes[i].ids) for i in range(n)])],primitive_nodes=np.concatenate([routes[i].ids for i in range(n)]),primitive_ticks=np.concatenate([routes[i].ticks for i in range(n)]),stride=stride,reverse=False);tmp.replace(path)

def load_raw(path,g,d,cfg,stride):
    with np.load(path,allow_pickle=False) as z:
        if str(z['instance_hash'])!=d['instance_hash'] or not np.array_equal(z['nodes'],g[0]) or int(z['stride'])!=stride:raise ValueError('witness mismatch')
        off=z['primitive_offsets'];ids=z['primitive_nodes'];ticks=z['primitive_ticks'];n=len(d['starts']) if 'starts' in d else len(off)-1
        if off.shape!=(n+1,) or off[0]!=0 or off[-1]!=len(ids) or len(ids)!=len(ticks) or np.any(np.diff(off)<2):raise ValueError('invalid offsets')
        if not all(np.issubdtype(x.dtype,np.integer) for x in (off,ids,ticks)) or np.any(ids<0) or np.any(ids>=len(g[0])):raise ValueError('invalid primitive metadata')
        duration={(int(u),int(v)):int(t) for u,v,t in zip(np.repeat(np.arange(len(g[0])),np.diff(g[1])),g[2],g[3])}
        routes={}
        for i,(a,b) in enumerate(zip(off[:-1],off[1:])):
            rr=ids[a:b];tt=ticks[a:b]
            if rr[0]!=i or rr[-1]!=i+n or tt[0]!=0 or np.any(np.diff(tt)<=0):raise ValueError('invalid endpoint or time')
            for u,v,dt in zip(rr[:-1],rr[1:],np.diff(tt)):
                if u!=v and ((int(u),int(v)) not in duration or dt<duration[int(u),int(v)]):raise ValueError('invalid motion primitive')
            routes[i]=make_route(g[0],rr,tt,stride,cfg)
        return routes


def main():
    ap=argparse.ArgumentParser();ap.add_argument('file');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--budget',type=float,default=25);ap.add_argument('--no-pack',action='store_true');a=ap.parse_args();t=time.perf_counter();a.out.mkdir(parents=True,exist_ok=False)
    d,cfg,g,cap,stride,cut,order,_=initialize(a.file,'staggered');builder=SerialWitness(g,len(order),cfg,order,a.seed)
    count=0;moves=None
    while time.perf_counter()<t+a.budget-5:
        moves,r=builder.build(min(t+a.budget-5,time.perf_counter()+25),max_actions=2500);count+=1;print('seed',count,r,flush=True)
        if moves is not None:break
    if moves is None:
        (a.out/'seed.json').write_text(json.dumps(dict(status='NO_COMPLETE_WITNESS',attempts=count,elapsed=time.perf_counter()-t,seed=a.seed),indent=2));return
    routes=pack_moves(g,len(order),cfg,stride,moves,t+a.budget,not a.no_pack);print('packed',score(routes),'serial',sum(int(ticks[-1]) for _,_,ticks in moves),'elapsed',time.perf_counter()-t,flush=True)
    save_raw(routes,g,d,cfg,stride,a.out/'seed.npz');(a.out/'seed.json').write_text(json.dumps(dict(status='COMPLETE_DIAGNOSTIC',score=score(routes),serial_ticks=sum(int(ticks[-1]) for _,_,ticks in moves),actions=len(moves),elapsed=time.perf_counter()-t,cap=cap,seed=a.seed),indent=2))
if __name__=='__main__':main()
