"""Rolling joint configurations on V53 roadmap, with actual gate actions.
Exact timetable, flexible owner order, or readiness-based direction batches.
All robots present even while blocked or at a goal. Fixed H unless explicit
diagnostic horizon factor. Original strict verifier and external audit."""
import argparse,json,sys,time,ctypes
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'));sys.path.insert(0,str(HERE.parent/'v51'))
from witness_solver import initialize
from region_schedule import model,decompose
from capacity_schedule import candidates
from roadmap_probe import fp,ip,lp
from light_support import Route,expand,validate_save
lib=ctypes.CDLL(str(HERE/'rolling_kernel.so'))
lib.rolling_plan.argtypes=[fp,ctypes.c_int,ip,ip,ip,ip,ip,ctypes.c_int,ctypes.c_int,ctypes.c_int,
 *([ctypes.c_double]*4),ip,ctypes.c_int,ip,*([ctypes.c_int]*9),ip,ip,ip,ip,lp]
lib.rolling_plan.restype=ctypes.c_int
KEYS='checks cache_hits assign_calls forced rollbacks steps commits rejected simultaneous_goals max_launched rollout_attempts backtracks deepest_tick'.split()

def event_rows(s,m,n,cap,mode):
    D=m[3];rows=[];bygate=[[] for _ in m[0]];off=[0]
    for i,seq in enumerate(s['slots']):
        for z in seq:
            a=len(rows);rows.append([i,z['entry'],z['exit'],z['duration'],z['gate'],z['direction'],z['tick'],cap,-1,0,0])
            bygate[z['gate']].append(a)
        off.append(len(rows))
    # Vehicle-specific latest times use static room travel and correct
    # second-gate precedence. Fixed owner mode also tightens gate sequence.
    for i in range(n):
        node=n+i;latest=cap
        for e in range(off[i+1]-1,off[i]-1,-1):
            r=rows[e];latest-=int(D[r[2],node])+r[3];r[7]=latest;node=r[1]
    for seq in bygate:
        seq.sort(key=lambda j:rows[j][6]);prev=-1;phase=0
        for e in seq:
            if prev>=0 and rows[prev][5]!=rows[e][5]:phase+=1
            rows[e][8]=prev;rows[e][9]=phase;prev=e
    if mode==1:
        for e in sorted(range(len(rows)),key=lambda j:rows[j][6],reverse=True):
            r=rows[e];p=r[8]
            if p>=0:rows[p][7]=min(rows[p][7],r[7]-max(s['gap'],rows[p][3]+s['switch'] if rows[p][5]!=r[5] else 0))
            if e>off[r[0]]:p=e-1;rows[p][7]=min(rows[p][7],r[7]-rows[p][3]-int(D[rows[p][2],r[1]]))
    return np.array(rows,np.int32).reshape(-1,11),np.array(off,np.int32)

def solve(file,mode=2,budget=5.,seed=0,output=None,progress=None,absolute_deadline=None,orientation=None,roll=10,branches=3,beam=2,hfactor=1):
    t0=time.perf_counter();deadline=min(t0+budget,absolute_deadline) if absolute_deadline else t0+budget
    d,cfg,g,original_cap,stride,_,order,score=initialize(file,'staggered');n=len(order);cap=int(original_cap*hfactor)
    m=model(d,g,cfg,stride,cap)
    cc=candidates(m,n,cap,3,5,min(deadline-.2,time.perf_counter()+.7),8,'peak')
    if orientation is not None:cc=[z for z in cc if z['firsts']==list(orientation)]
    chosen=next((z for z in cc if decompose(z,m,g,n,cap,stride,cfg) is not None),None)
    r=dict(instance=Path(file).stem,instance_hash=d['instance_hash'],mode=mode,original_cap=original_cap,cap_ticks=cap,strict_success=False,status='failed')
    if chosen is None:r['status']='no_schedule';return r
    r['schedule']=chosen;rows,off=event_rows(chosen,m,n,cap,mode)
    ids=np.zeros((n,cap+1),np.int32);ticks=ids.copy();counts=np.zeros(n,np.int32);stats=np.zeros(13,np.int64);actual=np.full(len(rows),-1,np.int32)
    D=np.ascontiguousarray(np.where(np.isfinite(m[3]),m[3],100000000),dtype=np.int32)
    region=np.ascontiguousarray(m[4],dtype=np.int32)
    avail=int(1000*(deadline-time.perf_counter()-(1.15 if n>=60 else .68)))
    if avail<1:r['status']='preparation_timeout';return r
    rc=lib.rolling_plan(g[0],len(g[0]),*g[1:],region,D,n,stride,cap,cfg.dt,cfg.v_max,cfg.a_max,cfg.r_agent,
                       rows.ravel(),len(rows),off,len(m[0]),chosen['gap'],chosen['switch'],seed,avail,mode,roll,branches,beam,ids.ravel(),ticks.ravel(),counts,actual,stats)
    r.update(stats=dict(zip(KEYS,map(int,stats))),actual_ticks=actual.tolist(),rc=int(rc),events_launched=int(np.sum(actual>=0)),events_total=len(rows))
    if rc==1:
        routes={i:Route(ids[i,:k].copy(),ticks[i,:k].copy(),expand(g[0],ids[i,:k],ticks[i,:k],stride,cfg)) for i,k in enumerate(counts) if k>=1}
        if len(routes)==n:
            r['solution_ticks']=max(int(q.ticks[-1]) for q in routes.values())
            if all(q.ids[-1]==n+i for i,q in routes.items()) and r['solution_ticks']<=cap:
                validate_save(routes,g,d,cfg,stride,deadline,output,r)
                if hfactor!=1:r['relaxed_diagnostic_valid']=r['strict_success'];r['strict_success']=False;r['status']='relaxed_horizon_diagnostic'
    r['elapsed_s']=time.perf_counter()-t0
    if progress:Path(progress).write_text(json.dumps(r['stats']))
    return r

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--mode',type=int,choices=[0,1,2],default=2);a.add_argument('--budget',type=float,default=5);a.add_argument('--seed',type=int,default=0);a.add_argument('--output');a.add_argument('--progress');a.add_argument('--absolute-deadline',type=float);a.add_argument('--orientation',nargs=2,type=int);a.add_argument('--roll',type=int,default=10);a.add_argument('--branches',type=int,default=3);a.add_argument('--beam',type=int,default=2);a.add_argument('--hfactor',type=float,default=1);x=a.parse_args()
    print(json.dumps(solve(x.file,x.mode,x.budget,x.seed,x.output,x.progress,x.absolute_deadline,x.orientation,x.roll,x.branches,x.beam,x.hfactor)),flush=True)
