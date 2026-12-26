"""Native/physical success and instance-clustered paired comparisons."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.summarize_revision import residual_summary

def flags(col):
    return col.astype(str).str.lower().map({"true":1.,"false":0.,"1":1.,"0":0.,"1.0":1.,"0.0":0.})

def analyze(df,reference="CR-PR/full",bootstrap=5000):
    df=df.copy()
    df["method"]=np.where(df.method.eq("CR-PR"),df.method+"/"+df.ablation,df.method)
    keys=["env_name","n_agents","instance_id","instance_hash"]
    if df[keys+["method","seed"]].isna().any().any(): raise ValueError("Missing case identity")
    if df.duplicated(keys+["method","seed"]).any(): raise ValueError("Duplicate run keys")
    for k in ("success","strict_success"):
        df[k]=flags(df[k])
        if df[k].isna().any(): raise ValueError(f"Missing {k}")
    df["native_success"]=flags(df.get("native_success",pd.Series(index=df.index,dtype=object)))
    # Count *observed returned solutions* against all attempted native runs;
    # do not mistake unobserved solver status for a definitive native failure.
    df["native_solution_returned"]=df.native_success.eq(1.).astype(float)
    df["native_status_observed"]=df.native_success.notna().astype(float)
    df.loc[df.method.str.startswith("CR-PR/"),["native_solution_returned","native_status_observed"]]=np.nan
    if "domain" in df and df.domain.nunique()!=1: raise ValueError("Do not pool independent domains")
    df["t_e2e_success_ms"]=df.t_e2e_ms.where(df.success.eq(1))
    if "timeout_ms" in df:
        df["par2_ms"]=np.where(df.success.eq(1),df.t_e2e_ms,2*df.timeout_ms)
    else: df["par2_ms"]=np.nan
    df["timeout"]=df.status.eq("timeout").astype(float)
    for k in ("soc_ratio","makespan"):
        df[k+"_accepted"]=df[k].where(df.success.eq(1)) if k in df else np.nan
    metrics=["success","strict_success","native_solution_returned","native_status_observed","timeout","t_e2e_ms","t_e2e_success_ms","par2_ms","soc_ratio_accepted","makespan_accepted"]
    inst=df.groupby(keys+["method"],dropna=False)[metrics].mean().reset_index()
    summary=inst.groupby(["env_name","n_agents","method"])[metrics].mean().reset_index()
    summary=summary.merge(inst.groupby(["env_name","n_agents","method"]).size().rename("instances").reset_index())
    summary=summary.merge(df.groupby(["env_name","n_agents","method"]).size().rename("runs").reset_index())
    ref=inst[inst.method.eq(reference)]
    if ref.empty: raise ValueError(f"Missing reference {reference}")
    rng=np.random.default_rng(123); rows=[]
    for method in sorted(set(inst.method)-{reference}):
        b=inst[inst.method.eq(method)]
        paired=ref.merge(b,on=keys,how="outer",suffixes=("_ref","_other"),indicator=True,validate="one_to_one")
        if not paired._merge.eq("both").all(): raise ValueError(f"Unpaired instance set for {method}; don't combine independent domains or unmatched densities")
        for (env,n),g in paired.groupby(["env_name","n_agents"]):
            d=(g.success_ref-g.success_other).to_numpy()
            samples=d[rng.integers(len(d),size=(bootstrap,len(d)))].mean(axis=1)
            valid=g.soc_ratio_accepted_ref.notna() & g.soc_ratio_accepted_other.notna()
            rows.append(dict(env_name=env,n_agents=n,reference=reference,method=method,instances=len(d),
                success_difference=d.mean(),low95=np.quantile(samples,.025) if len(d)>1 else np.nan,
                high95=np.quantile(samples,.975) if len(d)>1 else np.nan,
                common_solved_instances=int(valid.sum()),
                common_solved_soc_ratio_difference=(g.loc[valid,"soc_ratio_accepted_ref"]-g.loc[valid,"soc_ratio_accepted_other"]).mean()))
    # Existing residual helper expects boolean-style flags.
    residuals=residual_summary(df.assign(success=df.success.astype(int)))
    return summary,pd.DataFrame(rows),residuals

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",nargs="+"); p.add_argument("--out",required=True)
    p.add_argument("--sizes",help="Comma-separated densities to retain")
    p.add_argument("--reference",default="CR-PR/full")
    a=p.parse_args()
    parts=[]
    for f in a.csv:
        d=pd.read_csv(f)
        protocol=Path(f).parent/"protocol.json"
        if protocol.exists():
            expected=json.loads(protocol.read_text()).get("expected_runs")
            if expected is not None and len(d)!=expected:
                raise ValueError(f"Incomplete experiment CSV: {f}; {len(d)} of {expected}")
        parts.append(d)
    df=pd.concat(parts,ignore_index=True)
    if a.sizes: df=df[df.n_agents.isin([int(v) for v in a.sizes.split(",")])]
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for name,table in zip(("summary","paired","residuals"),analyze(df,a.reference)):
        table.to_csv(out/(name+".csv"),index=False)
if __name__=="__main__": main()
