from __future__ import annotations
import cProfile,pstats,pathlib,sys,time,json
from src.cr_pr import CRPR
from src.instances import load_instance,environment_from_instance
from src.config import CRPRConfig
from scripts.run_benchmark import _load_config
for name in sys.argv[1:]:
    p=pathlib.Path(name);d=load_instance(p);e=environment_from_instance(d)
    cfg=CRPRConfig.from_mapping(_load_config('config_v41.yaml'))
    prof=cProfile.Profile();c=None;t=time.perf_counter();r={}
    prof.enable()
    try:
        c=CRPR(e,len(d['starts']),cfg,seed=0,instance_id=int(d['instance_id']),starts=d['starts'],goals=d['goals'])
        r=c.run()
    except (TimeoutError,RuntimeError) as ex: r={'error':str(ex)}
    finally: prof.disable()
    print('\nPROFILE',p.stem,'elapsed',time.perf_counter()-t,'candidates',getattr(c,'candidate_count',None),'init_ms',getattr(c,'initialization_ms',None))
    print({k:r.get(k) for k in ['success','status','initial_colliding_pairs','error']})
    stats=pstats.Stats(prof).strip_dirs().sort_stats('cumulative')
    stats.print_stats(22)
    stats.sort_stats('tottime').print_stats(12)
