"""Re-use EXACT prior geometry files; free-order and relaxed-H CP controls,
independent pair BFS for structural fixed-path incompatibility, positive
control against a previously independently audited solution."""
from pathlib import Path
import argparse,time,json,itertools,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'));sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from light_support import Route,expand
from geometry_retime import solve_template,template
from retime_oracle import bfs_pair
from fragments import Piece,fast_clash

def loadgeom(p,g,cfg,stride):
    z=np.load(p);ids=z['ids'] if 'ids' in z else z['primitive_nodes'];ticks=z['ticks'] if 'ticks' in z else z['primitive_ticks'];off=z['offsets'] if 'offsets' in z else z['primitive_offsets']
    assert np.array_equal(g[0],z['nodes'])
    return {i:Route(ids[a:b],ticks[a:b],expand(g[0],ids[a:b],ticks[a:b],stride,cfg)) for i,(a,b) in enumerate(zip(off[:-1],off[1:]))}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--geometry-root',type=Path,required=True);a.add_argument('--out',required=True);a.add_argument('--positive',type=Path);a.add_argument('--positive-input',type=Path);a.add_argument('--positive-run-record',type=Path);a.add_argument('files',nargs='+');x=a.parse_args()
    with open(x.out,'x') as f:
        if x.positive:
            d,cfg,g,cap,stride,*_=initialize(x.positive_input,'staggered');geom=loadgeom(x.positive,g,cfg,stride)
            s={'slots':[[] for _ in geom]}
            if x.positive_run_record:
                r0=next(r for r in map(json.loads,x.positive_run_record.read_text().splitlines()) if r['instance']==x.positive_input.stem and r['mode']=='peak' and r['strict_external_success'])
                s=r0['worker']['schedule']
            for delta in (0,None):
                _,r=solve_template(d,cfg,g,cap,stride,s,geom,delta,time.perf_counter()+15,bool(x.positive_run_record))
                f.write(json.dumps(dict(type='audited_positive',instance=x.positive_input.stem,result=r))+'\n');f.flush();print('positive',delta,r['status'],flush=True)
        for file in x.files:
            d,cfg,g,cap,stride,*_=initialize(file,'staggered');geom=loadgeom(x.geometry_root/(Path(file).stem+'_geometry.npz'),g,cfg,stride)
            for h in (cap,cap*2):
                _,r=solve_template(d,cfg,g,h,stride,{'slots':[[] for _ in geom]},geom,None,time.perf_counter()+15,False)
                f.write(json.dumps(dict(type='free_order',instance=Path(file).stem,cap=h,result=r))+'\n');f.flush();print(Path(file).stem,h,r['status'],r['best_pairs'],flush=True)
            # Exact pair BFS from the same geometry (no gate order).
            pairs=[];ts={i:template(p) for i,p in geom.items()};deg={i:0 for i in geom}
            full={i:Piece(i,p.ids,np.r_[p.ticks[:-1],cap],np.ascontiguousarray(p.samples[np.minimum(np.arange(cap*stride+1),len(p.samples)-1)])) for i,p in geom.items()}
            for i,j in itertools.combinations(geom,2):
                if fast_clash(full[i],full[j],stride,cfg):pairs.append((i,j));deg[i]+=1;deg[j]+=1
            pairs.sort(key=lambda ij:(-sum(deg[k] for k in ij),ij))
            results=[]
            for i,j in pairs[:80]:
                b=bfs_pair(g[0],[ts[i],ts[j]],cfg,stride,cap*2,time.perf_counter()+.35)
                results.append(dict(owners=[i,j],**b))
                if sum(r['status']=='INFEASIBLE' for r in results)>=3:break
            f.write(json.dumps(dict(type='pair_bfs',instance=Path(file).stem,cap=cap*2,initial_conflicting_pairs=len(pairs),results=results))+'\n');f.flush()
            print(Path(file).stem,'pairs checked',len(results),'conditional pair infeasible',sum(r['status']=='INFEASIBLE' for r in results),flush=True)
