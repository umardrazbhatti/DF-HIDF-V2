"""Kaggle controller. Verified private inputs, GPU isolation, and resumable per-case output."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import (FRACTIONS, METHODS, POLICY, REFS, STAGES, TOL_COVERAGE, TOL_P, TOL_RESIDUAL, atomic, perturbations,
                    require, selected, sha, summarize_case)
from analysis import summary

INPUT = "36b1e553bde8f17b2748f837095fe7d4fd792ed636b6c7a60431eceade03dec8"
COUNTS = dict(pilot=10, E11=1202, E12=711, E13=487)
BIN = "trace_b_v1.bin"
SRC = Path(__file__).resolve().parent
PREVIOUS_E11 = "28126672711e95be3ff9900c041639da517d5bcb"
RECOVERY_E11 = "f52352dc7ad83c45f142cd29dd377db906108bd5"
LIVE_E11 = "5a231a6c2b88eb23e4f6681847f70d8a9070e896"


def locate(root, scratch):
    paths = list(root.rglob(BIN))
    if not paths:
        bundles = list(root.rglob("trace-b-inputs.zip"))
        require(len(bundles)==1, "Attach the private trace-b-inputs dataset once")
        with zipfile.ZipFile(bundles[0]) as z:
            require(z.namelist()==[BIN] and z.getinfo(BIN).file_size==1444652347, "Wrong input ZIP")
            paths = [Path(z.extract(BIN,scratch))]
    require(len(paths)==1, "Multiple input bundles attached")
    return paths[0]


def prepare(path, base=None):
    require(sha(path)==INPUT, "Wrong input hash. Check the private dataset version")
    with zipfile.ZipFile(path) as z:
        assets = json.loads(z.read("assets.json"))
        require(sorted(z.namelist())==sorted([*assets,"assets.json"]), "Invalid input manifest")
        cases = json.loads(z.read("cases.json"))
        require(len(cases)==len({c["case"] for c in cases})==1212, "Wrong cohort")
        for stage,n in COUNTS.items():
            require(len(selected(cases,stage))==n, stage+" selection changed")
        for c in cases:
            require(re.fullmatch("[a-z0-9_]+",c["case"]), "Invalid case ID")
            require(len(c["coverage"])==49 and len(c["mask_fake"])==len(c["mask_original"])==9,
                    "Incomplete reference measurements")
            require(all(len(c["maps"][k])==49 for k in (*METHODS,"center")), "Missing maps")
            if c["dataset"]=="HiDF":
                for name in (c["target"],c["donor"],*c["candidates"]):
                    if name:
                        require("hidf/"+Path(name).stem+"_T16.npy" in assets, "Missing crop")
            else:
                for name in (c["video"]+".mp4",c["target"]+".mp4",c["video"]+".npz"):
                    require("ff/"+name in assets,"Missing FF++ asset")
        if base is not None:
            for name,h in assets.items():
                target = (base/name).resolve()
                require(base.resolve() in target.parents,"Invalid input path")
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src,dst)
                require(sha(target)==h,"Damaged asset "+name)
    print(f"Verified {len(assets)} assets in the pinned bundle. Cases {COUNTS}",flush=True)
    return cases


def run_id(stage, revision):
    require(re.fullmatch("[0-9a-f]{40}",revision), "Use a full revision")
    return hashlib.sha256(f"{INPUT}/{revision}/{stage}/{POLICY}".encode()).hexdigest()


def compatible(source,stage,run):
    return source==run or (stage=="E11" and source in
                           {run_id(stage,r) for r in (PREVIOUS_E11,RECOVERY_E11,LIVE_E11)})


def validate(row,c,stage,run):
    require(row["case"]==c["case"] and compatible(row["run"],stage,run) and row["stage"]==stage,
            "Incompatible checkpoint record")
    if "reviewed_crop" in c:
        require(row["run"]==run and row.get("crop_sha256")==c["reviewed_crop"],
                "Record lacks verified replacement crop")
    require(all(row[k]==c[k] for k in ("detector","control","idx","method","group")), "Case mismatch")
    s = row["scores"]
    if stage=="E12":
        keys = {name for name,_,_ in perturbations(c["coverage"],c["idx"])}
    else:
        keys = {"mask",*REFS}
        if stage!="E13":
            keys.update(c["maps"])
    require(keys==set(s), "Incomplete orderings")
    if stage=="E11":
        require(row["prob"]>=c["threshold"] and abs(row["prob"]-c["prob"])<=TOL_P and
                abs(row["p_original"]-c["p_original"])<=TOL_P, "Prediction or eligibility changed")
        require(len(row["coverage"])==49 and
                max(abs(x-y) for x,y in zip(row["coverage"],c["coverage"]))<=TOL_COVERAGE,
                "Inconsistent coverage")
        require(row["seed"]==c["idx"]+(3000 if c["dataset"]=="HiDF" else 4000), "Wrong noise seed")
    for r in s.values():
        for side in ("fake","original"):
            value = r[side]
            curve = value["curve"]
            require(len(curve)==len(FRACTIONS) and all(0<=p<=1 for p in curve)
                    and abs(sum(curve)/len(curve)-value["score"])<=3e-7, "Invalid deletion curve")
            require(0<=value["residual"]<=TOL_RESIDUAL,"Unconverged imputation in record")
            if "solver" in value:
                errors = value["fraction_residuals"]
                require(value["solver"]=="direct_float64" and value["initial_residual"]>TOL_RESIDUAL
                        and len(errors)==len(FRACTIONS) and all(0<=e<=TOL_RESIDUAL for e in errors)
                        and max(errors)==value["residual"],"Invalid fallback diagnostics")
        require(r["ordinary"]==r["fake"]["score"] and
                r["paired"]==r["ordinary"]-r["original"]["score"], "Score mismatch")
        if stage=="E13":
            require(set(r["alternatives"])=={"nearest","draw0","draw1","draw2"}, "Missing references")
    if stage=="pilot":
        require(set(row["check"])=={"fake","original"}, "Missing pilot comparisons")
    expected = summarize_case(stage,row)
    require(row["metrics"].keys()==expected.keys(), "Missing measurements")
    if stage=="E11":
        for k,value in expected.items():
            actual = row["metrics"][k]
            require((math.isclose(actual,value,abs_tol=1e-10) if isinstance(value,float)
                     and actual is not None else actual==value),"Inconsistent E11 measurement")
    json.dumps(row,allow_nan=False)


def recover(root,work,dest,cases,stage,run):
    lookup = {c["case"]:c for c in cases}
    seen = {}
    def accept(key,raw,digest):
        require(key in lookup and hashlib.sha256(raw).hexdigest()==digest, "Invalid checkpoint checksum or key")
        if key in seen:
            require(seen[key]==digest, "Conflicting completed records for "+key)
            return
        validate(json.loads(raw),lookup[key],stage,run)
        seen[key] = digest
        (dest/"records"/(key+".json")).write_bytes(raw)

    def restore(raw,reader):
        meta = json.loads(raw)
        require(compatible(meta["run"],stage,run) and meta["stage"]==stage and
                meta["input_sha"]==INPUT and meta["expected"]==len(cases) and
                meta["completed"]==len(meta["records"]), "Incompatible resume or input cohort")
        for key,digest in meta["records"].items():
            require(key in lookup, "Unknown case")
            accept(key,reader("records/"+key+".json"),digest)

    filename = f"trace-b-{stage.lower()}-resume.zip"
    archives = set(root.rglob(filename))
    if stage=="E11":
        archives.update(root.rglob("trace-b-e11-resume*.zip"))
        if (work/filename).is_file():
            archives.add(work/filename)
    for zpath in sorted(archives):
        with zipfile.ZipFile(zpath) as z:
            restore(z.read("checkpoint.json"),z.read)
    for p in sorted(root.rglob("checkpoint.json")):
        meta = json.loads(p.read_bytes())
        if meta.get("input_sha")==INPUT and meta.get("stage")==stage:
            restore(p.read_bytes(),lambda name:(p.parent/name).read_bytes())
    for folder in sorted(work.glob("trace_b_"+stage+"_*/")):
        if folder==dest or not (folder/"run.json").is_file():
            continue
        require(compatible(json.loads((folder/"run.json").read_bytes())["run"],stage,run),
                "Incompatible working directory")
        for path in sorted((folder/"records").glob("*.json")):
            accept(path.stem,path.read_bytes(),sha(path))
    return seen


def checkpoint(dest,work,cases,stage,run,seen,final=False,failed=False):
    lookup = {c["case"]:c for c in cases}
    for path in sorted((dest/"records").glob("*.json")):
        key = path.stem
        if key not in seen:
            validate(json.loads(path.read_bytes()),lookup[key],stage,run)
            seen[key] = sha(path)
    complete = len(seen)==len(cases) and final and not failed
    state = dict(stage=stage,run=run,input_sha=INPUT,records=seen,expected=len(cases),
                 completed=len(seen),complete=complete,failed=failed)
    atomic(dest/"checkpoint.json",state)
    if complete:
        atomic(dest/"summary.json",summary(stage,cases,dest))
    archive = work/f"trace-b-{stage.lower()}-resume.zip"
    tmp = archive.with_suffix(".part")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(dest.glob("*.json")):
            z.write(p,p.name)
        for key in sorted(seen):
            p = dest/"records"/(key+".json")
            z.write(p,"records/"+p.name)
    os.replace(tmp,archive)
    print(f"{stage} {len(seen)}/{len(cases)} saved to {archive}",flush=True)
    return complete


def setup(packages):
    cmd = [sys.executable,"-I","-m","pip","install","-q","--target",str(packages),"--no-deps"]
    subprocess.run(cmd+["timm==1.0.26","facenet-pytorch==2.5.3","efficientnet_pytorch==0.7.1"],check=True)
    subprocess.run(cmd+["decord==0.6.0"],check=True)


def launch(pending,job,scratch,devices,report):
    workers = []
    dest = Path(job["dest"])
    try:
        for i,gpu in enumerate(devices):
            keys = pending[i::len(devices)]
            if not keys:
                continue
            spec = scratch/f"job{i}.json"
            atomic(spec,dict(job,keys=keys,repeat=keys[:1] if job["stage"]=="pilot" else [],
                             cache=str(scratch/f"cache{i}")))
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1",TRACE_ROAD_MAX_ITER="6000")
            workers.append(subprocess.Popen([sys.executable,"-I","-B","-u",str(SRC/"worker.py"),str(spec)],env=env))
        last = time.time()
        while any(p.poll() is None for p in workers):
            if any(p.poll() not in (0,None) for p in workers):
                (dest/"STOP").touch()
            if time.time()-last>=120:
                report()
                last = time.time()
            time.sleep(2)
        require(all(p.returncode==0 for p in workers), "Worker failure. Inspect the private error log")
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
                p.wait()


def main():
    start = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=Path("/kaggle/input"))
    parser.add_argument("--work",type=Path,default=Path("/kaggle/working"))
    parser.add_argument("--stage",choices=STAGES,default="pilot")
    parser.add_argument("--hours",type=float,default=2)
    parser.add_argument("--revision")
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--min-restored",type=int,default=0)
    args = parser.parse_args()
    require(.2<=args.hours<=11,"Set a 0.2 to 11 hour target")
    root,work,stage = args.input.resolve(),args.work.resolve(),args.stage
    require(root.is_dir(),"Missing input folder")
    scratch = Path(tempfile.mkdtemp(prefix="trace-b-"))
    base = scratch/"private"
    cases = selected(prepare(locate(root,scratch),None if args.preflight else base),stage)
    print(f"Selected {len(cases)} cases for {stage}",flush=True)
    require(0<=args.min_restored<=len(cases),"Invalid minimum restore count")
    if args.preflight and not args.min_restored:
        return
    run = run_id(stage,args.revision or "")
    if args.preflight:
        dest = scratch/"resume_check"
        (dest/"records").mkdir(parents=True)
        checked = recover(root,work,dest,cases,stage,run)
        require(len(checked)>=args.min_restored, f"Only {len(checked)} valid cases restored")
        print(f"Verified {len(checked)} restored cases without starting CUDA")
        return
    work.mkdir(parents=True,exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="trace_b_"+stage+"_",dir=work))
    (dest/"records").mkdir()
    seen = recover(root,work,dest,cases,stage,run)
    require(len(seen)>=args.min_restored,
            f"Only {len(seen)} restored. Attach the latest private checkpoint before continuing.")
    previous = []
    if stage=="E11":
        for key in sorted(seen):
            row = json.loads((dest/"records"/(key+".json")).read_bytes())
            if row["run"]==run_id(stage,PREVIOUS_E11):
                previous.append(key)
    pending = [c["case"] for c in cases if c["case"] not in seen]
    deadline = start+3600*args.hours-300
    job = dict(stage=stage,run=run,revision=args.revision,base=str(base),dest=str(dest),
               deadline=deadline,packages=str(scratch/"packages"))
    atomic(dest/"run.json",dict(run=run,revision=args.revision,stage=stage,input_sha=INPUT,
                                policy=POLICY,started=start,deadline=deadline,restored=len(seen),
                                earlier_revision=PREVIOUS_E11 if previous else None,earlier_cases=previous))
    def report(final=False,failed=False):
        return checkpoint(dest,work,cases,stage,run,seen,final,failed)
    print(f"Restored {len(seen)} complete cases, {len(pending)} pending",flush=True)
    if pending:
        print("Next case",pending[0],flush=True)
    if pending:
        try:
            import torch
            count = min(2,torch.cuda.device_count())
            require(count>0,"Enable a T4 GPU pair in notebook settings")
            ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str,range(count)))).split(",")[:count]
            print("Devices", [torch.cuda.get_device_name(i) for i in range(count)],flush=True)
            setup(job["packages"])
            launch(pending,job,scratch,ids,report)
        except BaseException:
            report(True,True)
            raise
    complete = report(True)
    print("COMPLETE" if complete else "PARTIAL. Attach the last output to resume.",flush=True)
    print(f"Elapsed {(time.time()-start)/60:.1f} minutes. Private output folder {dest}",flush=True)


if __name__=="__main__":
    main()
