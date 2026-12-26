"""Adapters for pinned author implementations. No replacement search algorithms."""
from __future__ import annotations
import argparse, math, os, re, subprocess, tempfile, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scripts.baselines.representation import write_grid, roadmap
from src.geometry import synchronized_distances, segment_to_rect_distance
from src.instances import obstacles_from_arrays

PAIR=re.compile(r"\((-?\d+),\s*(-?\d+)\)")
def parse_grid(path,n,lacam=False,xy_order=False):
    rows={}
    solved=False
    for line in path.read_text().splitlines():
        if line.strip()=="solved=1": solved=True
        m=re.match(r"^(\d+):" if lacam else r"^Agent\s+(\d+)\s*:",line)
        if not m: continue
        key=int(m[1])
        if key in rows: raise ValueError("Duplicate path row")
        vals=np.array(PAIR.findall(line[m.end():]),dtype=int)
        if not len(vals): raise ValueError("Empty path row")
        rows[key]=vals[:,::-1] if lacam or xy_order else vals
    if lacam:
        if not solved or sorted(rows)!=list(range(len(rows))) or any(len(v)!=n for v in rows.values()):
            raise ValueError("Unsolved or malformed LaCAM log")
        return [np.array([rows[t][i] for t in range(len(rows))]) for i in range(n)]
    if sorted(rows)!=list(range(n)): raise ValueError("Missing agents")
    return [rows[i] for i in range(n)]

def grid_paths(paths,free,xy,s,g,steps):
    expanded=[]; padded=[]
    for i,p in enumerate(paths):
        if p.ndim!=2 or p.shape[1]!=2 or (p<0).any() or (p>=free.shape).any():
            raise ValueError("Grid path outside map")
        if not free[p[:,0],p[:,1]].all() or np.max(np.abs(np.diff(p,axis=0)).sum(axis=1),initial=0)>1:
            raise ValueError("Invalid grid transition")
        if not np.array_equal(p[0],s[i]) or not np.array_equal(p[-1],g[i]):
            raise ValueError("Wrong native endpoints")
        padded.append(p)
        pts=xy[p[:,0],p[:,1]]
        expanded.append(np.concatenate([np.linspace(a,b,steps+1)[:-1] for a,b in zip(pts[:-1],pts[1:])]+[pts[-1:]]))
    horizon=max(map(len,padded))
    q=np.stack([np.concatenate((p,np.repeat(p[-1:],horizon-len(p),axis=0))) for p in padded])
    for i in range(horizon):
        if len(set(map(tuple,q[:,i])))!=len(q): raise ValueError("Native vertex conflict")
        if i:
            moves=set()
            for a,b in zip(q[:,i-1],q[:,i]):
                a,b=tuple(a),tuple(b)
                if a!=b and (b,a) in moves: raise ValueError("Native swap conflict")
                moves.add((a,b))
    length=max(2,max(map(len,expanded)))
    result=np.stack([np.concatenate((p,np.repeat(p[-1:],length-len(p),axis=0))) for p in expanded])
    soc=sum(int(np.flatnonzero(np.any(p!=p[-1],axis=1))[-1]+1) if np.any(p!=p[-1]) else 0 for p in padded)
    return result,soc

def ccbs_input(folder,data,limit):
    nodes,edges,s,g,scale=roadmap(data)
    root=ET.Element("graphml"); graph=ET.SubElement(root,"graph",id="G",edgedefault="directed")
    for i,(x,y) in enumerate(nodes/scale):
        ET.SubElement(ET.SubElement(graph,"node",id=f"n{i}"),"data",key="key0").text=f"{x:.16g},{y:.16g}"
    for i,j in edges: ET.SubElement(graph,"edge",source=f"n{i}",target=f"n{j}")
    m=folder/"map.xml"; ET.ElementTree(root).write(m)
    tasks=ET.Element("root")
    for a,b in zip(s,g): ET.SubElement(tasks,"agent",start_id=str(a),goal_id=str(b))
    t=folder/"task.xml"; ET.ElementTree(tasks).write(t)
    cfg=ET.Element("root"); alg=ET.SubElement(cfg,"algorithm")
    for k,v in dict(use_cardinal="true",use_disjoint_splitting="true",hlh_type=2,connectedness=2,
                    focal_weight=1,agent_size=float(data["radius"])/scale,timelimit=limit,precision=1e-7).items():
        ET.SubElement(alg,k).text=str(v)
    c=folder/"config.xml"; ET.ElementTree(cfg).write(c)
    return m,t,c,scale

def parse_ccbs(log,data,scale,return_native_metrics=False):
    root=ET.parse(log).getroot(); summary=root.find("log/summary")
    n=len(data["starts"]); dt=float(data["dt"]); unit=scale/float(data["v_max"])
    agents={}
    for ag in root.findall("log/agent"):
        i=int(ag.attrib["number"])
        if i in agents or not 0<=i<n: raise ValueError("Invalid CCBS agent")
        times=[0.]; pts=[data["starts"][i]]
        for sec in ag.findall("path/section"):
            a=np.array([float(sec.attrib["start_i"]),float(sec.attrib["start_j"])])*scale
            b=np.array([float(sec.attrib["goal_i"]),float(sec.attrib["goal_j"])])*scale
            duration=float(sec.attrib["duration"])*unit
            if not np.isfinite(duration) or duration<0 or not np.allclose(a,pts[-1],atol=1e-7,rtol=0):
                raise ValueError("Invalid CCBS action")
            if duration<=1e-12:
                if np.linalg.norm(a-b)>1e-8: raise ValueError("Zero-duration movement")
                continue
            if np.linalg.norm(a-b)>float(data["v_max"])*duration+1e-6:
                raise ValueError("CCBS action exceeds speed")
            times.append(times[-1]+duration); pts.append(b)
        if not np.allclose(pts[-1],data["goals"][i],atol=1e-7,rtol=0): raise ValueError("CCBS goal mismatch")
        agents[i]=(times,np.array(pts))
    if len(agents)!=n or summary is None: raise ValueError("Missing CCBS solution")
    horizon=max(1,math.ceil(max(t[-1] for t,p in agents.values())/dt))
    grid=np.arange(horizon+1)*dt
    arr=np.stack([np.column_stack([np.interp(grid,agents[i][0],agents[i][1][:,a]) for a in (0,1)]) for i in range(n)])
    cost=float(summary.attrib["flowtime"])*unit
    if not return_native_metrics: return arr,cost
    # Audit exact native asynchronous action breakpoints, not only resampling.
    r=float(data["radius"]); collisions=0; obstacle_hits=0
    obs=obstacles_from_arrays(data)
    for i,(ti,pi) in agents.items():
        for a,b in zip(pi[:-1],pi[1:]):
            if any(segment_to_rect_distance(a,b,o)<r-1e-12 for o in obs):
                obstacle_hits+=1
        for j in range(i):
            tj,pj=agents[j]
            times=np.union1d(ti,tj)
            ai=np.column_stack([np.interp(times,ti,pi[:,k]) for k in (0,1)])
            aj=np.column_stack([np.interp(times,tj,pj[:,k]) for k in (0,1)])
            if (synchronized_distances(ai,aj)<2*r-1e-12).any(): collisions+=1
    return arr,cost,dict(native_action_pair_conflicts=collisions,native_action_obstacle_hits=obstacle_hits,
                         native_action_geometry_ok=not (collisions or obstacle_hits))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver",choices=["cbsh2","eecbs","lacam","lns2","iss","ccbs"],required=True)
    p.add_argument("--binary",required=True); p.add_argument("--model-dir")
    p.add_argument("--instance",required=True); p.add_argument("--output",required=True)
    p.add_argument("--timeout-s",type=float,required=True); p.add_argument("--seed",type=int,required=True)
    p.add_argument("--iss-initial-solutions",type=int,default=30)
    a=p.parse_args(); started=time.perf_counter()
    deadline=min(started+a.timeout_s,float(os.environ.get("CRPR_DEADLINE_MONOTONIC","inf")))
    binary=Path(a.binary).resolve()
    if not binary.is_file(): p.error(f"Missing upstream binary: {binary}")
    with np.load(a.instance,allow_pickle=False) as f: data={k:f[k] for k in f.files}
    n=len(data["starts"]); solver=a.solver
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp); out=folder/"paths.txt"
        def budget(): return max(.001,deadline-time.perf_counter()-.50)
        try:
            if solver=="ccbs":
                m,t,c,scale=ccbs_input(folder,data,budget())
                # Refresh the time limit after representation construction.
                tree=ET.parse(c); tree.find("algorithm/timelimit").text=str(budget()); tree.write(c)
                command=[str(binary),str(m),str(t),str(c)]
            else:
                m,scen,free,xy,s,g,steps=write_grid(folder,data)
                limit=budget()
                if solver=="lacam":
                    command=[str(binary),"-m",str(m),"-i",str(scen),"-N",str(n),"-t",str(max(1,math.ceil(limit))),"-s",str(a.seed),"-o",str(out)]
                else:
                    command=[str(binary),"-m",str(m),"-a",str(scen),"-k",str(n),"-t",str(limit),"--outputPaths",str(out)]
                    if solver in ("cbsh2","lns2","iss"): command+=["--seed",str(a.seed)]
                    if solver=="eecbs": command+=["--suboptimality","1.5"]
                    if solver=="lns2": command+=["--maxIterations=100000000","--initLNS=true",f"--neighborSize={min(16,n)}"]
                    if solver=="iss":
                        model=Path(a.model_dir or "").resolve()
                        if not (model/"trained_ml_model.txt").is_file(): raise ValueError("Missing frozen ISS model")
                        command+=["--modus=testML","--numLNSRuns=1",f"--neighborSize={min(16,n)}",f"--numInitialSolutions={a.iss_initial_solutions}","--pathResults",str(model)]
            prep_ms=(time.perf_counter()-started)*1000
            native_start=time.perf_counter()
            proc=subprocess.run(command,timeout=max(.001,deadline-time.perf_counter()-.05),capture_output=True,text=True,cwd=folder)
            solve_ms=(time.perf_counter()-native_start)*1000
            print(proc.stdout[-1500:],flush=True)
            if proc.returncode: raise ValueError(f"Native exit {proc.returncode}: {proc.stderr[-500:]}")
            ml_matches=re.findall(r"ISS_ML_PREDICTION_OK candidates=(\d+)",proc.stdout)
            if solver=="iss" and ml_matches!=[str(a.iss_initial_solutions)]:
                raise ValueError("ISS did not complete the requested learned prediction")
            if solver!="ccbs" and not out.exists():
                print("native_unsolved",flush=True); return 3
            extra={}
            if solver=="ccbs":
                if "Soulution found: true" not in proc.stdout: print("CCBS unsolved",flush=True); return 3
                paths,cost,extra=parse_ccbs(folder/"task_log.xml",data,scale,True)
                kind="sum_arrival_time_s"
            else:
                paths,cost=grid_paths(parse_grid(out,n,solver=="lacam",solver=="iss"),free,xy,s,g,steps)
                kind="sum_arrival_steps"
            iterations=re.search(r"iterations = (\d+)",proc.stdout)
            if iterations: extra["native_iterations"]=int(iterations[1])
            np.savez_compressed(a.output,paths=paths,dt=data["dt"],native_success=True,native_cost=cost,
                native_cost_kind=kind,native_status="solved",representation_ms=prep_ms,native_search_ms=solve_ms,
                **extra,**({"native_ml_inference_ok":True,"native_ml_candidates":int(ml_matches[0])} if solver=="iss" else {}),
                native_log=(folder/"task_log.xml" if solver=="ccbs" else out).read_text(),native_stdout=proc.stdout)
        except subprocess.TimeoutExpired as exc:
            print((exc.stdout or b"").decode(errors="replace")[-1500:] if isinstance(exc.stdout,bytes) else (exc.stdout or "")[-1500:],flush=True)
            print("native_timeout",flush=True); return 124
        except (ValueError,OSError,ET.ParseError,KeyError) as exc:
            print(str(exc),flush=True); return 2
    return 0

if __name__=="__main__": raise SystemExit(main())
