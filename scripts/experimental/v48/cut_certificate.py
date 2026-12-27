"""Continuous terminal separator certificate for wall-bounded one-lane gaps.

For wall axis q, the legal disc-centre section at x in the wall is the
closed segment S. When a stationary terminal centre p lies within 2r
of both endpoints of S with strict margin, convexity of distance implies
all legal centres in S lie strictly within 2r of p. If the wall spans the
whole bounded environment except this gap, any start-goal demand on
opposite sides must cross S. This does not establish infeasibility or
minimum throughput for the whole instance.
"""
from __future__ import annotations
import argparse,json,pathlib,math
import numpy as np
from resources import corridors
from src.instances import load_instance,environment_from_instance

def full_wall(env,q,x,yl,yh,r):
    # Verify the outer wall portions reach the two workspace boundaries
    # at this exact cross-section. This certificate is intentionally
    # restricted to rectangles, with no claim for arbitrary obstacle maps.
    rect=[o for o in env.obstacles if hasattr(o,'xmin')]
    span=lambda o,d: (o.xmin,o.xmax) if d==0 else (o.ymin,o.ymax)
    lower=any(span(o,q)[0]<=x<=span(o,q)[1] and span(o,1-q)[0]<=1e-9 and abs(span(o,1-q)[1]-(yl-r))<=1e-8 for o in rect)
    upper=any(span(o,q)[0]<=x<=span(o,q)[1] and span(o,1-q)[1]>=env.bounds[1-q]-1e-9 and abs(span(o,1-q)[0]-(yh+r))<=1e-8 for o in rect)
    return lower and upper

def certificate(file):
    d=load_instance(file);env=environment_from_instance(d);r=float(d['radius']);s,g=d['starts'],d['goals'];n=len(s);records=[]
    for q,l,h,yl,yh in corridors(env,r):
        for kind,points in (('start',s),('goal',g)):
            for i,p in enumerate(points):
                # Restrict to a real interior cross-section; at the physical
                # wall boundary choose a point infinitesimally inside.
                x=float(np.clip(p[q],l+1e-7,h-1e-7))
                if not full_wall(env,q,x,yl,yh,r):continue
                far=max(math.hypot(x-p[q],yl-p[1-q]),math.hypot(x-p[q],yh-p[1-q]))
                margin=2*r-far
                if margin<=1e-8:continue
                cross=((s[:,q]<x)&(g[:,q]>x))|((s[:,q]>x)&(g[:,q]<x));cross[i]=False
                ids=np.flatnonzero(cross)
                records.append(dict(kind=kind,robot=i,point=p.tolist(),axis=q,section_x=x,center_interval=[yl,yh],
                    clearance_margin_m=margin,mandatory_demands=len(ids),agents=ids.tolist(),relation='cross after blocker first vacates section' if kind=='start' else 'cross before permanent goal occupation'))
    return dict(instance=pathlib.Path(file).stem,instance_hash=d['instance_hash'],certificates=records,
                start_blockers=sum(x['kind']=='start' for x in records),goal_blockers=sum(x['kind']=='goal' for x in records),
                max_mandatory_demands=max((x['mandatory_demands'] for x in records),default=0))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');x=a.parse_args()
    for f in x.files:print(json.dumps(certificate(f)),flush=True)
