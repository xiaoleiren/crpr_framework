"""Compare replayable timed witnesses and old fixed geometry without
claiming that changed paths, detours or transient goals are individually
necessary. Movement-edge sequence comparison requires identical roadmaps."""
from pathlib import Path
import argparse,json,itertools
import numpy as np
from src.instances import load_instance

def read(path,d):
    z=np.load(path,allow_pickle=False);old='ids' in z.files;off=z['offsets' if old else 'primitive_offsets'];ids=z['ids' if old else 'primitive_nodes'];ticks=z['ticks' if old else 'primitive_ticks'];xy=z['nodes'];n=len(d['starts']);stride=int(z['stride']);assert len(off)==n+1
    seq=[];moves=[];waits=[];arrival=[];dist=[];goal_departures=[];cross=[];extra=[]
    # This map has two rectangular walls, each split around one opening.
    # Detect wall axes only for Narrow; count strict side changes of endpoints.
    gates=sorted({float((a+c)/2) for a,b,c,e in d['rectangles']}) if d['env_name']=='Narrow' else []
    def crossings(points,x):
        s=np.sign(points[:,0]-x);s=s[s!=0];return int(np.count_nonzero(s[1:]!=s[:-1]))
    for i,(a,b) in enumerate(zip(off[:-1],off[1:])):
        rr=ids[a:b];tt=ticks[a:b];dt=np.diff(tt);m=rr[:-1]!=rr[1:];points=xy[rr];assert rr[0]==i and rr[-1]==i+n
        seq.append(tuple(zip(rr[:-1][m].tolist(),rr[1:][m].tolist())));moves.append(int(dt[m].sum()));waits.append(int(dt[~m].sum()));arrival.append(int(tt[-1]));dist.append(float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()));goal_departures.append(int(np.count_nonzero((rr[:-1]==i+n)&m)))
        counts=[crossings(points,x) for x in gates];required=[int((d['starts'][i,0]-x)*(d['goals'][i,0]-x)<0) for x in gates];cross.append(counts);extra.append(sum(counts)-sum(required))
    batches=[]
    if 'paths' in z.files:
        X=z['paths']
        for gate in gates:
            events=[]
            for i,x in enumerate(X[:,:,0]):
                ts=np.flatnonzero(x!=gate);sg=np.sign(x[ts]-gate);v=np.flatnonzero(sg[1:]!=sg[:-1])
                events.extend((float(ts[j]+(gate-x[ts[j]])/(x[ts[j+1]]-x[ts[j]])*(ts[j+1]-ts[j]))*float(d['dt']),int(sg[j+1]),i) for j in v)
            events.sort();groups=[]
            for t,direction,i in events:
                if not groups or groups[-1]['direction']!=direction:groups.append(dict(direction=direction,first_s=t,last_s=t,owners=[i]))
                else:groups[-1]['last_s']=t;groups[-1]['owners'].append(i)
            batches.append(dict(gate=gate,count=len(events),switches=max(0,len(groups)-1),batch_sizes=[len(b['owners']) for b in groups],batches=groups))
    dt=float(d['dt'])*stride;return dict(file=str(path),original_geometry=old,max_tick=max(arrival),primitive_makespan_s=max(arrival)*dt,sum_primitive_arrival_s=sum(arrival)*dt,sum_movement_s=sum(moves)*dt,sum_explicit_wait_s=sum(waits)*dt,movement_actions=sum(map(len,seq)),path_length_m=sum(dist),temporary_goal_departures=sum(goal_departures),owners_departed_goal=sum(v>0 for v in goal_departures),gate_midplanes=gates,gate_crossings=np.sum(cross,axis=0).tolist(),extra_gate_crossings=sum(extra),owners_extra_crossings=sum(v>0 for v in extra),gate_batches=batches),seq,xy

def main():
    a=argparse.ArgumentParser();a.add_argument('instance');a.add_argument('paths',nargs='+');a.add_argument('--out',type=Path,required=True);x=a.parse_args();d=load_instance(x.instance);data=[read(p,d) for p in x.paths];comparisons=[]
    for (a,s,g),(b,r,h) in itertools.combinations(data,2):
        same=np.array_equal(g,h);comparisons.append(dict(a=a['file'],b=b['file'],same_graph=same,owners_changed=sum(i!=j for i,j in zip(s,r)) if same else None))
    z=dict(instance_hash=d['instance_hash'],witnesses=[p[0] for p in data],comparisons=comparisons);x.out.write_text(json.dumps(z,indent=2));print(json.dumps(z,indent=2))
if __name__=='__main__':main()
