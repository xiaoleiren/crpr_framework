"""Audit necessary geometric event bounds on saved successful trajectories.
Uses sample brackets, never substitutes these bounds for independent
analytic primitive/FCL validation. Bounds are conservative, and failures
in the necessary condition are diagnostic errors requiring investigation.
"""
import json,pathlib,argparse
import numpy as np
from src.instances import load_instance
from cut_certificate import certificate
from event_lower_bound import rest_bound

def audit(instance,trajectory):
    d=load_instance(instance);dt=float(d['dt']);v=float(d['v_max']);acc=float(d['a_max'])
    with np.load(trajectory,allow_pickle=False) as z:
        assert str(z['instance_hash'])==d['instance_hash'];p=z['paths']
    failed=[];events=0;min_slack=float('inf')
    for rec in certificate(instance)['certificates']:
        q,x=rec['axis'],rec['section_x'];i=rec['robot']
        margin=rec['clearance_margin_m'];bound=rest_bound(margin,v,acc)
        if rec['kind']=='start':
            k=np.flatnonzero(np.linalg.norm(p[i]-d['starts'][i],axis=1)>1e-9)
            dep=max(0,int(k[0])-1)*dt if len(k) else (len(p[i])-1)*dt
        else:
            k=np.flatnonzero(np.linalg.norm(p[i]-d['goals'][i],axis=1)>1e-9)
            arr=(int(k[-1])+1)*dt if len(k) else 0.
        for j in rec['agents']:
            vals=p[j,:,q]-x;ks=np.flatnonzero((vals[:-1]<0)!=(vals[1:]<0))
            if not len(ks):
                failed.append(dict(owner=i,other=j,reason='required crossing absent'));continue
            # Use a conservative sample bracket for the first crossing.
            t0=float(ks[0])*dt;t1=t0+dt;events+=1
            slack=(t1-dep-bound) if rec['kind']=='start' else (arr-t0-bound)
            min_slack=min(min_slack,slack)
            if slack< -2*dt-1e-7:failed.append(dict(owner=i,other=j,kind=rec['kind'],slack_s=slack))
    return dict(instance=pathlib.Path(instance).stem,trajectory=pathlib.Path(trajectory).name,instance_hash=d['instance_hash'],necessary_relations_checked=events,
        min_conservative_slack_s=min_slack if np.isfinite(min_slack) else None,event_bound_pass=not failed,violations=failed)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('instance');a.add_argument('trajectory');x=a.parse_args();print(json.dumps(audit(x.instance,x.trajectory)))
