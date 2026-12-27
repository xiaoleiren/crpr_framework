"""Frozen fresh conditional interface comparison: equal switch/padding,
headway 2 vs 3, then ownership repair only on the 3-tick arm.
Offline diagnostic, not official solver performance."""
import argparse,time,json
from pathlib import Path
from region_schedule import model,candidates,decompose
from witness_solver import initialize
from reassign import conditional,improve
from fragments import fast_clash

def probe(file):
    d,cfg,g,cap,stride,_,order,_=initialize(file,'staggered');n=len(order);m=model(d,g,cfg,stride,cap);out=[]
    for gap in (2,3):
        cc=candidates(m,n,cap,gap,5,time.perf_counter()+4,8)
        s=next((s for s in cc if decompose(s,m,g,n,cap,stride,cfg) is not None),None)
        row=dict(instance=Path(file).stem,hash=d['instance_hash'],gap=gap,pad=5,switch=8)
        if s is None:out.append(dict(row,status='no_decomposition'));continue
        dec=decompose(s,m,g,n,cap,stride,cfg);tasks,trans,anchors=dec;static={**trans,**anchors}
        paths,fail,unk=conditional(tasks,static,m,g,cfg,stride,time.perf_counter()+8,limit=.2)
        for p in paths.values():
            if any(fast_clash(p,q,stride,cfg) for q in static.values()):raise RuntimeError('conditional collision')
        row.update(schedule=s,total=len(tasks),feasible=len(paths),failures=len(fail),unknown=len(unk),complete_individual_agents=sum(all(t.key in paths for t in tasks if t.owner==i) for i in range(n)))
        if gap==3:
            z=improve(s,m,g,n,cap,stride,cfg,time.perf_counter()+5,max_swaps=80,initial=(paths,fail,unk))
            ss,(tt,gg,aa),pp,ff,uu,rr=z
            static2={**gg,**aa}
            for p in pp.values():
                if any(fast_clash(p,q,stride,cfg) for q in static2.values()):raise RuntimeError('reassigned collision')
            row.update(reassignment=rr,final_schedule=ss,final_feasible=len(pp),final_individual_agents=sum(all(t.key in pp for t in tt if t.owner==i) for i in range(n)))
        out.append(row)
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',type=Path,required=True);x=a.parse_args()
    with x.out.open('x') as f:
        for file in x.files:
            for r in probe(file):
                f.write(json.dumps(r)+'\n');f.flush();print(r['instance'],r['gap'],r.get('feasible'),r.get('total'),r.get('final_feasible'),r.get('unknown'),flush=True)
