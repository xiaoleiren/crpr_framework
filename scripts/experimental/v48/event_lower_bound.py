"""Continuous necessary precedence graph, not a routing solver.

Nodes: each robot's first departure S, permanent final arrival G, and
its first crossing C of each certified section between the endpoints.
Each edge represents a necessary precedence with a nonnegative duration
lower bound (speed or motion-from-rest bound). Violated/acyclic static
robot-level priority is not the same as feasible/infeasible event order.
The graph intentionally omits same-direction headway, lateral dynamics,
waiting-space occupancy and collisions. A lower bound below the horizon
does NOT imply feasibility.
"""
import argparse,json,math
import numpy as np
from collections import defaultdict,deque
from cut_certificate import certificate
from src.instances import load_instance

def rest_bound(dist,v,a):
    threshold=v*v/(2*a)
    if dist<=threshold:return math.sqrt(2*dist/a)
    return v/a+(dist-threshold)/v

def event_bound(file):
    d=load_instance(file);s,g=d['starts'],d['goals'];N=len(s);v=float(d['v_max']);acc=float(d['a_max'])
    cert=certificate(file)['certificates'];sections=sorted(set((rec['axis'],rec['section_x']) for rec in cert))
    nodes=set();edges={};points={};cyclic=False
    def edge(a,b,w):
        nodes.update((a,b));edges[(a,b)]=max(edges.get((a,b),0.),float(w))
    for i in range(N):
        S=('S',i);G=('G',i);edge(S,G,np.linalg.norm(g[i]-s[i])/v)
        # Only along one travel axis, so ordered first crossings are known.
        # For other geometries, do not invent a total order across axes.
        for q in (0,1):
            crossed=[(a,x) for a,x in sections if a==q and min(s[i,q],g[i,q])<x<max(s[i,q],g[i,q])]
            crossed.sort(key=lambda p:p[1],reverse=g[i,q]<s[i,q])
            prev=S;last=s[i,q]
            for a,x in crossed:
                C=('C',i,a,x);edge(prev,C,abs(x-last)/v);prev=C;last=x
            if crossed:edge(prev,G,abs(g[i,q]-last)/v)
    for rec in cert:
        own=rec['robot'];q,x=rec['axis'],rec['section_x']
        # To cease blocking the entire section, the blocker must move
        # at least the strict geometric margin. Start/end rest-to-motion
        # speed/acceleration inequalities give an additional time bound.
        margin=rec['clearance_margin_m'];w=rest_bound(margin,v,acc)
        for i in rec['agents']:
            C=('C',i,q,x)
            if rec['kind']=='start':edge(('S',own),C,w)
            else:edge(C,('G',own),w)
    adj=defaultdict(list);degree={n:0 for n in nodes}
    for (a,b),w in edges.items():adj[a].append((b,w));degree[b]+=1
    Q=deque(n for n in nodes if degree[n]==0);dist={n:0. for n in nodes};count=0
    while Q:
        a=Q.popleft();count+=1
        for b,w in adj[a]:
            dist[b]=max(dist[b],dist[a]+w);degree[b]-=1
            if degree[b]==0:Q.append(b)
    cyclic=count!=len(nodes)
    return dict(instance=__import__('pathlib').Path(file).stem,instance_hash=d['instance_hash'],event_nodes=len(nodes),event_edges=len(edges),
        certificate_precedences=sum(x['mandatory_demands'] for x in cert),dag=not cyclic,
        longest_necessary_path_s=None if cyclic else max(dist[('G',i)] for i in range(N)),
        original_cap_s=math.ceil((2*np.linalg.norm(d['bounds'])/v+10)/.25)*.25)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('files',nargs='+');x=a.parse_args()
    for f in x.files:print(json.dumps(event_bound(f)),flush=True)
