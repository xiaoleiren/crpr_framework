"""Construct and independently validate a local staggered transit batch.
Synthetic staged endpoints, same Narrow geometry/dynamics/horizon; never
counts as solving the original random instance."""
import argparse,json,time,pathlib,math
import numpy as np
from light_support import CRPRConfig,_load_config,expand,Route,validate_save,load_instance,environment_from_instance
from src.instances import instance_hash
from resources import corridors,clearance

def make(file,out,n=7):
    d=load_instance(file);env=environment_from_instance(d);cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'));stride=round(.25/cfg.dt);bs=stride*cfg.dt
    out.mkdir(parents=True,exist_ok=False);results=[]
    for ix,(q,l,h,yl,yh) in enumerate(corridors(env,cfg.r_agent)):
        for mode,sep in [('center',.75),('staggered',.50)]:
            s=np.zeros((n,2));s[:,q]=l-1.5-sep*np.arange(n);s[:,1-q]=(yl+yh)/2 if mode=='center' else np.where(np.arange(n)%2==0,yl+.025,yh-.025)
            g=s.copy();g[:,q]+=h+1.5-s[-1,q]
            r=dict(gate=ix,mode=mode,n=n,strict_success=False)
            if np.any(s<cfg.r_agent) or np.any(g>np.asarray(env.bounds)-cfg.r_agent) or not clearance(s,g,env,cfg.r_agent).all():
                r['status']='staging_not_geometrically_valid';results.append(r);continue
            data=dict(d);data.update(starts=s,goals=g,instance_id=-5100-ix)
            data['instance_hash']=instance_hash(data)
            name=f'gate{ix}_{mode}';ip=out/(name+'_instance.npz');tp=out/(name+'_trajectory.npz')
            np.savez_compressed(ip,**data)
            xy=np.ascontiguousarray(np.r_[s,g]);L=float(np.linalg.norm(g[0]-s[0]));v=min(cfg.v_max,math.sqrt(L*cfg.a_max));T=2*v/cfg.a_max+max(0,L-v*v/cfg.a_max)/v;du=math.ceil(T/bs-1e-12)
            routes={i:Route(np.array([i,n+i],np.int32),np.array([0,du],np.int32),expand(xy,[i,n+i],[0,du],stride,cfg)) for i in range(n)}
            graph=(xy,None,None,None);cap=math.ceil((2*np.linalg.norm(env.bounds)/cfg.v_max+10)/bs)
            r.update(physical_ticks=du,cap_ticks=cap,instance_hash=data['instance_hash'],lateral_spacing=float(yh-yl-.05))
            if du<=cap:validate_save(routes,graph,data,cfg,stride,time.perf_counter()+20,tp,r)
            results.append(r)
    (out/'results.json').write_text(json.dumps(results,indent=2));return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--n',type=int,default=7);a=p.parse_args()
    for r in make(a.file,a.out,a.n):print(r['gate'],r['mode'],r['status'],r.get('physical_ticks'),r.get('strict_success'))
