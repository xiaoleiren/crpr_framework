import argparse,time,json
from pathlib import Path
from region_schedule import model,candidates
from witness_solver import initialize
from reassign import improve

def probe(file,budget=10):
    d,cfg,g,cap,stride,_,order,_=initialize(file,'staggered');n=len(order)
    m=model(d,g,cfg,stride,cap);s=candidates(m,n,cap,3,5,time.perf_counter()+3,8)[0]
    z=improve(s,m,g,n,cap,stride,cfg,time.perf_counter()+budget,max_swaps=100)
    if z is None:return dict(instance=Path(file).stem,status='no_schedule')
    s,dec,paths,fail,unknown,r=z
    return dict(instance=Path(file).stem,instance_hash=d['instance_hash'],schedule=s,fragments=len(dec[0]),**r)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');a.add_argument('--out',type=Path,required=True);a.add_argument('--budget',type=float,default=10);x=a.parse_args()
    with x.out.open('x') as f:
        for file in x.files:
            r=probe(file,x.budget);f.write(json.dumps(r)+'\n');f.flush()
            print(r['instance'],r.get('initial_failures'),r.get('final_failures'),r.get('accepted'),len(r.get('trials',[])),flush=True)
