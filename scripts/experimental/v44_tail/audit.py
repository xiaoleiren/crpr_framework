"""Independent reconstruction of analytic rest-to-rest primitives, offline.
This check is not part of the timed solver; never rescues a timeout.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
from src.instances import load_instance,environment_from_instance
from src.validation import validate_trajectory,_reference_distances
from src.config import CRPRConfig
from src.fcl_backend import FCLOracle
from scripts.run_benchmark import _load_config
from solver import strict_certificate

def require(condition,msg):
    if not condition:raise ValueError(msg)

def primitive_check(d,z,cfg):
    p=z['paths'];xy=z['nodes'];off=z['primitive_offsets'];ids=z['primitive_nodes'];ts=z['primitive_ticks']
    stride=int(z['stride']);rev=bool(z['reverse']);n=len(d['starts'])
    env=environment_from_instance(d);s,g=(d['goals'],d['starts']) if rev else (d['starts'],d['goals'])
    require(str(z['instance_hash'])==d['instance_hash'],'hash mismatch')
    require(abs(float(z['dt'])-cfg.dt)<1e-12 and stride>0,'time grid')
    require(p.ndim==3 and p.shape[0]==n and p.shape[2]==2 and np.isfinite(p).all(),'paths')
    require(xy.ndim==2 and xy.shape[1]==2 and np.isfinite(xy).all(),'nodes')
    require(off.shape==(n+1,) and off[0]==0 and off[-1]==len(ids)==len(ts) and np.all(np.diff(off)>=2),'offsets')
    require(all(np.issubdtype(x.dtype,np.integer) for x in (off,ids,ts)),'integer metadata')
    require(np.all(ids>=0) and np.all(ids<len(xy)),'node indices')
    samples=[];maxv=maxa=err=0.
    for i in range(n):
        ni=ids[off[i]:off[i+1]];ti=ts[off[i]:off[i+1]]
        x=xy[ni]
        require(ti[0]==0 and np.all(np.diff(ti)>0),'ticks')
        require(np.linalg.norm(x[0]-s[i])<=1e-9 and np.linalg.norm(x[-1]-g[i])<=1e-9,'primitive endpoints')
        require(np.all(x>=cfg.r_agent-1e-12) and np.all(x<=np.asarray(env.bounds)-cfg.r_agent+1e-12),'bounds')
        for ob in env.obstacles:
            require(np.all(_reference_distances(x[:-1],x[1:],ob)>=cfg.r_agent-1e-12),'primitive obstacle')
        segs=[x[:1]]
        for a,b,nt in zip(x[:-1],x[1:],np.diff(ti)*stride):
            L=float(np.linalg.norm(b-a));D=int(nt)*cfg.dt
            require(nt>0 and nt<p.shape[1],'primitive duration')
            if L<=1e-12:segs.append(np.tile(a,(nt,1)));continue
            # Independent normalized trapezoid: minimum duration by regime,
            # acceleration leg from triangular/trapezoid distance.
            if L<=cfg.v_max**2/cfg.a_max:
                t_acc=math.sqrt(L/cfg.a_max);t_cruise=0.;peak=cfg.a_max*t_acc
            else:
                t_acc=cfg.v_max/cfg.a_max;t_cruise=(L-cfg.v_max**2/cfg.a_max)/cfg.v_max;peak=cfg.v_max
            T=2*t_acc+t_cruise;require(D+1e-10>=T,'infeasible primitive duration')
            maxv=max(maxv,peak*T/D);maxa=max(maxa,cfg.a_max*(T/D)**2)
            tau=np.arange(1,nt+1,dtype=float)*T/nt
            # Integrate via min of two quadratic wings and linear cruise.
            dist=np.empty(nt);m1=tau<=t_acc;m3=tau>=T-t_acc;m2=~(m1|m3)
            dist[m1]=0.5*cfg.a_max*tau[m1]**2
            dist[m3]=L-0.5*cfg.a_max*(T-tau[m3])**2
            dist[m2]=peak*(tau[m2]-0.5*t_acc)
            segs.append(a+dist[:,None]*(b-a)/L)
        full=np.concatenate(segs);require(len(full)<=p.shape[1],'duration exceeds trajectory')
        samples.append(full[np.minimum(np.arange(p.shape[1]),len(full)-1)])
    reconstructed=np.stack(samples)
    if rev:reconstructed=reconstructed[:,::-1]
    err=float(np.max(np.abs(reconstructed-p)));require(err<=2e-10,'primitive/sample mismatch')
    require(maxv<=cfg.v_max+1e-10 and maxa<=cfg.a_max+1e-10,'analytic limits')
    return dict(primitive_ok=True,analytic_max_speed_m_s=maxv,analytic_max_acceleration_m_s2=maxa,primitive_reconstruction_max_error_m=err)

def audit(instance,trajectory):
    t=time.perf_counter();d=load_instance(instance);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));env=environment_from_instance(d)
    for key,attr in [('radius','r_agent'),('dt','dt'),('v_max','v_max'),('a_max','a_max')]:
        require(np.isclose(float(d[key]),getattr(cfg,attr),rtol=0,atol=1e-12),'config mismatch')
    with np.load(trajectory,allow_pickle=False) as z:
        primitive=primitive_check(d,z,cfg);p=z['paths']
    v=validate_trajectory(p,d['starts'],d['goals'],env,cfg)
    fcl,_=FCLOracle(env,cfg.r_agent).feasible(p);cert=strict_certificate(p,cfg)
    return dict(instance=Path(instance).stem,trajectory=Path(trajectory).name,**primitive,**v,**cert,fcl_ok=bool(fcl),audit_pass=bool(fcl and v['geometry_ok'] and v['kinematic_ok'] and v['endpoint_ok'] and cert['continuous_pair_certificate']),audit_s=time.perf_counter()-t)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('instance');ap.add_argument('trajectory');a=ap.parse_args();print(json.dumps(audit(a.instance,a.trajectory)))
