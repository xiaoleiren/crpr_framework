"""Fetch pinned original source, build, and generate immutable-run adapter manifests.

Ubuntu: sudo apt install git cmake g++ libboost-all-dev libeigen3-dev
For ISS: python -m pip install lightgbm==4.6.0
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
from scripts.baselines.patch_iss import patch, replace_once

UPSTREAMS={
 "cbsh2":("Jiaoyang-Li/CBSH2-RTC","a834df1e16c1668a677b68fef6699371c4233d33","cbs",True),
 "eecbs":("Jiaoyang-Li/EECBS","06ec70585dc4ad73177580a4ef91138335fd4d24","eecbs",True),
 "lacam":("Kei18/lacam","0a679a1b4ed0a7ff9a0d400ed72635ec31253f7b","main",False),
 "ccbs":("PathPlanning/Continuous-CBS","b8f45e166cf39ee7e8e06f0bfe4fbab0dee68932","CCBS",True),
 "lns2":("Jiaoyang-Li/MAPF-LNS2","1369823985a15944f9a339226d521f61605a6d17","lns",False),
 "iss":("isomorphist/ISS-MAPF-LNS","b3359eb18e7ca91502ee156a841618f3043af15d","lns",False)
}
MODEL="machine_learning/results/random-32-32-20-k-050-ns-16-initsol-030-runs-041"
LIGHTGBM=("microsoft/LightGBM","d02a01ac6f51d36c9e62388243bcb75c3b1b1774")
NAMES={"cbsh2":"CBSH2-RTC","eecbs":"EECBS","lacam":"LaCAM","ccbs":"CCBS","lns2":"MAPF-LNS2","iss":"ISS-MAPF-LNS"}
def run(cmd,**kw): subprocess.run(cmd,check=True,**kw)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def fetch(root,repo,rev):
    path=root/repo.split("/")[-1]
    if not path.exists():
        path.mkdir(parents=True)
        run(["git","init",str(path)])
        run(["git","-C",str(path),"remote","add","origin",f"https://github.com/{repo}.git"])
    # ISS contains roughly 1 GB of training/evaluation outputs. Retrieve only
    # source + the declared frozen model, never select among test checkpoints.
    sparse=None
    if repo=="isomorphist/ISS-MAPF-LNS":
        sparse=["/src/","/inc/","/CMakeLists.txt","/README.md","/LICENSE*",
                f"/{MODEL}/trained_ml_model.txt"]
    elif repo=="microsoft/LightGBM":
        sparse=["/include/","/LICENSE*"]
    if subprocess.run(["git","-C",str(path),"rev-parse","--verify","HEAD"],
                      capture_output=True).returncode:
        cmd=["git","-C",str(path),"fetch","--depth","1"]
        if sparse:
            run(["git","-C",str(path),"config","remote.origin.promisor","true"])
            run(["git","-C",str(path),"config","remote.origin.partialclonefilter","blob:none"])
            cmd.append("--filter=blob:none")
        run([*cmd,"origin",rev])
        if sparse:
            run(["git","-C",str(path),"sparse-checkout","set","--no-cone",*sparse])
        run(["git","-C",str(path),"checkout","--detach","FETCH_HEAD"])
    actual=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    if actual!=rev: raise RuntimeError(f"{path}: expected {rev}, got {actual}")
    return path

def build(root,solver,jobs,extra):
    repo,rev,target,deterministic=UPSTREAMS[solver]
    path=fetch(root,repo,rev)
    if solver=="lacam":
        run(["git","-C",str(path),"submodule","update","--init","third_party/argparse","third_party/googletest"])
    opts=[]
    if solver=="iss":
        import lightgbm
        if lightgbm.__version__!="4.6.0": raise RuntimeError("Use lightgbm==4.6.0")
        lgb=fetch(root,*LIGHTGBM)
        lib=Path(lightgbm.__file__).parent/"lib/lib_lightgbm.so"
        if not lib.is_file(): raise RuntimeError("Linux LightGBM shared library required")
        patch(path)
        opts += [f"-DLIGHTGBM_INCLUDE_DIR={lgb/'include'}",f"-DLIGHTGBM_LIBRARY={lib}"]
    # Boost.System is header-only since 1.69; multi_index is header-only.
    # Permit shared distro Boost libraries in lieu of ISS's static preference.
    cm=path/"CMakeLists.txt"
    if solver in {"cbsh2","eecbs","lns2","iss"}:
        replace_once(cm,"program_options system filesystem","program_options filesystem")
    if solver=="lns2":
        replace_once(path/"inc/PIBT/solver.h","<eigen3/Eigen/Core>","<Eigen/Core>")
    if solver=="iss":
        replace_once(cm,"set(Boost_USE_STATIC_LIBS ON)","set(Boost_USE_STATIC_LIBS OFF)")
    if solver=="ccbs":
        replace_once(cm,"find_package(Boost COMPONENTS multi_index)","find_package(Boost REQUIRED)")
        # Pinned CCBS bug: collision predicate and broad phase used its default
        # radius even when config.xml specified a different one.
        cbs=path/"cbs.cpp"
        text=cbs.read_text()
        if "CN_AGENT_SIZE" in text:
            if text.count("CN_AGENT_SIZE")!=4:
                raise RuntimeError("Unexpected CCBS radius references")
            cbs.write_text(text.replace("CN_AGENT_SIZE","config.agent_size"))
        elif text.count("config.agent_size")!=5:
            raise RuntimeError("Unexpected patched CCBS radius references")
    # Older upstream CMake projects need a compatibility floor in CMake 4.
    # CCBS's multi_index is header-only; its original CMake check needs include path.
    run(["cmake","-S",str(path),"-B",str(path/"build"),"-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_POLICY_VERSION_MINIMUM=3.5","-DBoost_NO_BOOST_CMAKE=ON",*extra,*opts])
    run(["cmake","--build",str(path/"build"),"--target",target,"-j",str(jobs)])
    binary=path/"build"/target
    command=[sys.executable,"-m","scripts.baselines.native","--solver",solver,"--binary",str(binary)]
    spec=dict(command=command,deterministic=deterministic,upstream=f"https://github.com/{repo}",
              revision=rev,binary_sha256=sha256(binary),
              upstream_diff_sha256=hashlib.sha256(subprocess.check_output(
                  ["git","-C",str(path),"diff","--binary","HEAD"])).hexdigest())
    if solver=="iss":
        model=path/MODEL
        model_file=model/"trained_ml_model.txt"
        blob=subprocess.check_output(["git","hash-object",str(model_file)],text=True).strip()
        if blob!="9ed26a95b58a8a05a3e4a543cb0c11c8f49427b3":
            raise RuntimeError("ISS model does not match frozen upstream blob")
        command+=["--model-dir",str(model)]
        spec.update(model_sha256=sha256(model/"trained_ml_model.txt"),model_path=str(model/"trained_ml_model.txt"),
                    patch_sha256=sha256(Path(__file__).with_name("patch_iss.py")),
                    lightgbm_revision=LIGHTGBM[1],lightgbm_sha256=sha256(lib))
    return spec

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="third_party"); p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--solvers",default=",".join(UPSTREAMS))
    p.add_argument("--manifest",default="experiments/adapters_native.json")
    p.add_argument("--cmake-option",action="append",default=[])
    a=p.parse_args(); root=Path(a.root).resolve(); root.mkdir(parents=True,exist_ok=True)
    dest=Path(a.manifest); dest.parent.mkdir(parents=True,exist_ok=True)
    existing=json.loads(dest.read_text()) if dest.exists() else {}
    for solver in a.solvers.split(","):
        if solver not in UPSTREAMS: p.error(f"Unknown solver: {solver}")
        existing[NAMES[solver]]=build(root,solver,a.jobs,a.cmake_option)
        dest.write_text(json.dumps(existing,indent=2)+"\n")
    print(dest)

if __name__=="__main__": main()
