"""Matched V53 hard fragment solver, changing only timetable selection."""
import argparse,json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v53'))
from fragment_solver import solve
from capacity_schedule import candidates,pressure,retime

def main():
    a=argparse.ArgumentParser()
    a.add_argument('file');a.add_argument('--mode',choices=['peak','batch','cp','cpcontrol','joint','peakjoint','peakmatched'],default='peak')
    a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5)
    a.add_argument('--output');a.add_argument('--progress');a.add_argument('--absolute-deadline',type=float)
    x=a.parse_args();reports=[]
    def select(m,n,cap,gap,pad,deadline,switch):
        cc=candidates(m,n,cap,gap,pad,deadline,switch,'batch' if x.mode=='batch' else 'peak')
        if x.mode in ('cp','cpcontrol') and cc and not cc[0]['missing_events']:
            rem=max(0,deadline-time.perf_counter()-.03)
            if rem>.05:
                r,rep=retime(cc[0],m,n,cap,rem,capacity=x.mode=='cp');reports.append(rep)
                if r is not None:cc=[r]+cc
        for s in cc:s['pressure']=pressure(s,m,n,cap)
        return cc
    jr=None
    if x.mode in ('joint','peakjoint'):
        from joint_repair import joint
        jr=joint
    result=solve(x.file,x.seed,x.budget,x.output,x.absolute_deadline,x.progress,
                 mode='matched' if x.mode=='peakmatched' else 'fragment',
                 schedule_selector=None if x.mode=='joint' else select,joint_repair=jr)
    result['mode']=x.mode;result['cp_reports']=reports
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
