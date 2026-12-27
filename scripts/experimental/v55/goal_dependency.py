"""Descriptive dependencies in an already timed witness. If another path
sweeps the exclusion disc of a goal, its permanent hold must begin after
that contact. This is not a transferable cut on arbitrary future geometry.
"""
import argparse,json
from pathlib import Path
import numpy as np
from src.instances import load_instance

def analyze(instance,path):
    d=load_instance(instance);z=np.load(path,allow_pickle=False);X=z['paths'];n=len(d['starts']);assert str(z['instance_hash'])==d['instance_hash'] and len(X)==n
    dt=float(d['dt']);rr=(2*float(d['radius'])+float(d['a_max'])*dt**2/4)**2;goals=d['goals'];ends=z['primitive_ticks'][z['primitive_offsets'][1:]-1]*int(z['stride']);tot=0;records=[]
    for j in range(n):
        a=X[:,:-1]-goals[j];b=X[:,1:]-goals[j];v=b-a;ww=np.sum(v*v,axis=-1);u=np.clip(np.divide(-np.sum(a*v,axis=-1),ww,out=np.zeros_like(ww),where=ww>0),0,1);hit=np.sum((a+u[...,None]*v)**2,axis=-1)<rr;hit[j]=False;owners=np.flatnonzero(hit.any(axis=1));ix=np.flatnonzero(hit.any(axis=0));tot+=len(owners)
        if len(ix):records.append(dict(owner=j,blocker_owners=owners.tolist(),last_blocked_s=(int(ix[-1])+1)*dt,final_primitive_s=int(ends[j])*dt,slack_s=(int(ends[j])-int(ix[-1])-1)*dt))
    return dict(contact_pairs=tot,goals_with_contact=len(records),goals_tight_1s=sum(x['slack_s']<=1 for x in records),goals_tight_2s=sum(x['slack_s']<=2 for x in records),records=sorted(records,key=lambda x:x['slack_s']))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('instance');a.add_argument('paths',nargs='+');a.add_argument('--out',type=Path,required=True);x=a.parse_args();r={str(q):analyze(x.instance,q) for q in x.paths};x.out.write_text(json.dumps(r,indent=2));print({k:{p:v for p,v in w.items() if p!='records'} for k,w in r.items()})
