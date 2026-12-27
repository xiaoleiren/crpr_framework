"""V50 adaptive temporal diversification, not a completeness result.
Certificate counts are necessary event precedences; graph-cut counts are
heuristic evidence. Both are evaluated only on currently unplanned demands.
"""
from dataclasses import dataclass, field
import numpy as np

@dataclass
class DirectionPolicy:
    cut: np.ndarray
    certified: np.ndarray
    contact: np.ndarray
    previous_failure: dict = field(default_factory=dict)
    counts: dict = field(default_factory=lambda: {'forward':0,'reverse':0})

    def scores(self, i, fixed):
        n = self.cut.shape[1]
        outstanding = np.ones(n, dtype=bool)
        outstanding[list(fixed)] = False
        outstanding[i] = False
        # Continuous separator obligations dominate finite-roadmap cuts;
        # endpoint contacts are weaker (one shortest reference route).
        return tuple(float(8*self.certified[k,outstanding].sum() +
                           3*self.cut[k,outstanding].sum() +
                           .25*self.contact[k,outstanding].sum())
                     for k in (i,n+i))

    def select(self, i, fixed, calls):
        start, goal = self.scores(i, fixed)
        reverse = goal > start if goal != start else calls % 4 == 3
        # Do not spin on the same failed direction for one robot.
        # Reconsider on success; alternate direction after failure even if
        # the reservation set evolved, as an explicit diversification rule.
        if i in self.previous_failure:
            reverse = not self.previous_failure[i]
        self.counts['reverse' if reverse else 'forward'] += 1
        return reverse, start, goal

    def record(self,i,reverse,success):
        if success:self.previous_failure.pop(i,None)
        else:self.previous_failure[i]=reverse

def certificate_matrix(n, certificates):
    mat=np.zeros((2*n,n),bool)
    for rec in certificates:
        row=rec['robot']+(n if rec['kind']=='goal' else 0)
        mat[row,rec['agents']]=True
    return mat

def contact_matrix(graph, n, radius, shortest):
    xy=graph[0];points=xy[:2*n];out=np.zeros((2*n,n),bool)
    for i in range(n):
        try: ids=shortest(graph,i,n)
        except ValueError: continue
        a,b=xy[ids[:-1]],xy[ids[1:]];v=b-a;vv=np.einsum('ij,ij->i',v,v)
        w=points[:,None,:]-a[None,:,:]
        t=np.clip(np.divide(np.sum(w*v,axis=2),vv,out=np.zeros((2*n,len(a))),where=vv>0),0,1)
        dist=np.linalg.norm(w-t[:,:,None]*v,axis=2)
        out[:,i]=np.any(dist<2*radius,axis=1)
        out[[i,n+i],i]=False
    return out
