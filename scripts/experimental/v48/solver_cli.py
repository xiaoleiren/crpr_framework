"""Stable V48 checkpoint entry point. The demonstrated V47 portfolio
remains the DEFAULT. Experimental algorithms are opt-in; a partial plan
does not become a solution. One method owns a single wall deadline.
"""
import argparse,pathlib,sys,subprocess
H=pathlib.Path(__file__).resolve().parent
METHODS={
 'v47':(H.parent/'v47'/'portfolio_solver.py',[]),
 'transit':(H/'resource_solver.py',['--mode','macro']),
 'express':(H/'express_solver.py',['--mode','macro']),
 'cut':(H/'cut_solver.py',['--mode','macro']),
 'joint_parking':(H/'joint_parking_solver.py',[]),
 'resource_lns':(H/'resource_lns_solver.py',['--mode','macro'])
}
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('file',type=pathlib.Path);a.add_argument('--method',choices=METHODS,default='v47');a.add_argument('--seed',type=int,default=0);a.add_argument('--budget',type=float,default=5.)
    a.add_argument('--output');a.add_argument('--progress');x=a.parse_args()
    p,params=METHODS[x.method]
    cmd=[sys.executable,str(p),str(x.file),'--seed',str(x.seed),'--budget',str(x.budget)]+params
    if x.output:cmd+=['--output',x.output]
    if x.progress:cmd+=['--progress',x.progress]
    # exec instead of launching an extra process; preserve timing.
    __import__('os').execv(sys.executable,cmd)
