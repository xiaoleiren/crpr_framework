import json
import sys
import numpy as np
import pytest
from scripts.run_benchmark import DEFAULT_CONFIG
from scripts.revision_suite import prepare, execute
from scripts.external_baseline import run_external
from src.instances import load_instance

def test_frozen_instances_and_tamper_check(tmp_path):
    path, = prepare(tmp_path,"smoke",DEFAULT_CONFIG)
    before = load_instance(path)
    assert prepare(tmp_path,"smoke",DEFAULT_CONFIG)==[path]
    assert load_instance(path)["instance_hash"]==before["instance_hash"]
    before["starts"] = before["starts"]+1
    np.savez(path,**before)
    with pytest.raises(ValueError,match="hash mismatch"):
        load_instance(path)

def test_external_and_resumable_suite(tmp_path):
    # Format/timeout/identity fixture, NOT a scientific baseline.
    script=tmp_path/"fixture.py"
    script.write_text("""import argparse
import numpy as np
p=argparse.ArgumentParser()
for x in ('instance','output','timeout-s','seed'): p.add_argument('--'+x)
a=p.parse_args()
with np.load(a.instance) as d:
    paths=np.stack((d['starts'],d['goals']),axis=1)
    np.savez(a.output,paths=paths,dt=d['dt'],native_success=True,native_cost=2.,native_cost_kind='fixture')
""")
    adapters={"fixture":{"command":[sys.executable,str(script)],"deterministic":True}}
    out=execute(tmp_path,"smoke",DEFAULT_CONFIG,[],adapters,5.)
    dest,= (out/"rows").glob("*.json")
    row=json.loads(dest.read_text())
    path,=prepare(tmp_path,"smoke",DEFAULT_CONFIG)
    assert row["instance_hash"]==load_instance(path)["instance_hash"]
    assert row["native_cost_kind"]=="fixture"
    assert row["strict_success"] is False
    assert (out/"raw_runs.csv").is_file()
    assert (out/"trajectories"/(dest.stem+".npz")).is_file()
    mtime=dest.stat().st_mtime_ns
    assert execute(tmp_path,"smoke",DEFAULT_CONFIG,[],adapters,5.)==out
    assert dest.stat().st_mtime_ns==mtime
    timeout=run_external(path,[sys.executable,"-c","import time; time.sleep(10)"],"fixture",0.05,0)
    assert timeout["status"]=="timeout" and not timeout["success"]

def test_priority_wait_resolves_crossing():
    import time
    from scripts.priority_delay import schedule
    from src.geometry import synchronized_distances
    a=np.array([[-1.,0.],[0.,0.],[1.,0.]])
    b=np.array([[0.,-1.],[0.,0.],[0.,1.]])
    result=schedule([a,b],.2,1,8,time.perf_counter()+1)
    assert result is not None
    assert np.min(synchronized_distances(result[0],result[1]))>=.4-1e-12
    assert np.array_equal(result[:,0],np.stack([a[0],b[0]]))
    assert np.array_equal(result[:,-1],np.stack([a[-1],b[-1]]))
