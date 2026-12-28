"""Frozen evaluation inputs and validation shared by the two independent Colab stages."""
from pathlib import Path
import hashlib
import json
import math
import shutil
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"package_b"))
import crop_review
import design as d
from design import require, sha
import run
import worker

BUNDLE = "trace-b-evaluation.zip"
MANIFEST = "10b9c52021caf021b436e52985addd7d735d61a1a92d567f94d27303594581bf"
FF_GET_PAIR = worker.get_pair
PUBLIC = ("ucf","f3net","recce","ffd","core","spsl")
METHODS = ("Deepfakes","Face2Face","FaceSwap","NeuralTextures")


def prepare(archive, base, stage):
    require(stage in ("E12","E13"), "Unsupported stage")
    require(archive.is_file(), f"Missing private archive {archive}")
    require(shutil.disk_usage(base.parent).free > 12 * 2**30, "Need 12 GiB free on the local VM")
    temp = base.parent/"staged.zip"
    print("Copying the private archive from Drive to local VM storage",flush=True)
    with archive.open("rb") as src,temp.open("xb") as dst:
        total = archive.stat().st_size
        copied = 0
        while chunk := src.read(8*1024**2):
            dst.write(chunk)
            copied += len(chunk)
            if copied%(256*1024**2)==0 or copied==total:
                print(f"Staging | {copied/2**30:.2f}/{total/2**30:.2f} GiB",flush=True)
    require(copied==total,"Incomplete transfer from Drive")
    base.mkdir()
    with zipfile.ZipFile(temp) as z:
        manifest = z.read("manifest.json")
        require(hashlib.sha256(manifest).hexdigest()==MANIFEST, "Unknown input version")
        meta = json.loads(manifest)
        assets = meta["assets"]
        require(meta["source"]==run.INPUT and meta["crop_review"]==crop_review.REVIEW and
                meta["pairs"]==323 and sorted(z.namelist())==sorted([*assets,"manifest.json"]),
                "Private inputs do not match the approved cohort")
        selected = [(key,h) for key,h in assets.items() if stage=="E12" or
                    not (key.startswith("ff/") or key=="weights/ff_xception.bin")]
        for index,(key,h) in enumerate(selected,1):
            dest = base/key
            require(base.resolve() in dest.resolve().parents, "Invalid member")
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(key) as src, dest.open("xb") as out:
                shutil.copyfileobj(src,out,1024**2)
            require(sha(dest)==h,"Bad asset "+key)
            if index%100==0 or index==len(selected):
                print(f"Inputs | {index}/{len(selected)} verified on VM",flush=True)
    review = json.loads((base/crop_review.MANIFEST).read_bytes())
    require(assets[crop_review.MANIFEST]==crop_review.REVIEW and
            assets[review["asset"]]==review["replacement"], "Reviewed crop is missing")
    cases = d.selected(json.loads((base/"cases.json").read_bytes()),stage)
    require(len(cases)==run.COUNTS[stage],"Incomplete cohort")
    pools = {}
    hidf = [c for c in cases if c["dataset"]=="HiDF"]
    require(len(hidf)==487 and len({c["pair"] for c in hidf})==323,"Bad paired inputs")
    used = {n for c in hidf for n in (c["target"],c["donor"]) if n}
    for c in hidf:
        require(c["pair"] in assets and len(c["exact_coverage"])==49 and
                np.max(np.abs(np.subtract(c["coverage"],c["exact_coverage"])))<=d.TOL_COVERAGE,
                "Stored mask differs from the frozen record")
        pool = tuple(c["candidates"])
        require(len(set(pool))==5 and used.isdisjoint(pool) and c["nearest"] in pool and
                pools.setdefault(c["block"],pool)==pool, "Reference pool mismatch")
        for video in (c["target"],*pool):
            require("hidf/"+Path(video).stem+"_T16.npy" in assets,"Missing reference clip")
    require(len(set().union(*pools.values()))==5*len(pools),"Reference groups overlap")
    for c in cases:
        if c["dataset"]=="FF++":
            require(stage=="E12" and all("ff/"+n in assets for n in
                    (c["video"]+".mp4",c["video"]+".npz",c["target"]+".mp4")),"Missing FF++ input")
    pilot = pilot_keys(cases,stage,review)
    weights = {model:assets["weights/"+model+".bin"] for model in ("main","sbi","ff_xception")}
    weights.update(json.loads((base/"dfb.json").read_bytes())["sha256"])
    return cases,pilot,weights


def pilot_keys(cases,stage,review):
    affected = [c for c in cases if c["case"] in review["cases"]]
    keys = [c["case"] for c in affected]
    require(sorted(keys)==review["cases"] and len(keys)==4 and
            {(c["detector"],c["control"]) for c in affected}==
            {(m,k) for m in ("main","sbi") for k in ("selfblend","paste")}, "Invalid pilot set")
    if stage=="E12":
        for i,model in enumerate(("ff_xception",*PUBLIC)):
            keys.append(min(c["case"] for c in cases if c["detector"]==model and
                            c["method"]==METHODS[i%4]))
    return keys


def pair(case,base,cache):
    """HiDF is strictly read-only. FF++ uses the original aligned-video reader."""
    if case["dataset"]=="FF++":
        return FF_GET_PAIR(case,base,cache)
    require(case["dataset"]=="HiDF" and "pair" in case, "Missing prepared input")
    original = worker.real_clip(base,case["target"])
    data = np.load(base/case["pair"],allow_pickle=False)
    require(data.shape==(1,16,3,224,224) and data.dtype==np.float32 and
            np.isfinite(data).all() and tuple(original.shape)==data.shape, "Unexpected prepared tensor")
    fake = worker.torch.from_numpy(data).to(original.device)
    cov = np.asarray(case["exact_coverage"],np.float32)
    err = float(np.max(np.abs(cov-case["coverage"])))
    require(err<=d.TOL_COVERAGE,"Prepared mask mismatch")
    return fake,original,cov,3000+case["idx"],err


def references(c):
    return dict(draw0=c["candidates"][0],draw1=c["candidates"][1],
                draw2=c["candidates"][2],nearest=c["nearest"])


def same_metrics(a,b):
    if isinstance(b,dict):
        return isinstance(a,dict) and a.keys()==b.keys() and all(same_metrics(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return isinstance(a,list) and len(a)==len(b) and all(same_metrics(x,y) for x,y in zip(a,b))
    if isinstance(b,float):
        return isinstance(a,(float,int)) and math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)
    return a==b


def validate(row,c,stage,identity,weight):
    require(row["run"]==identity and row["weight"]==weight and row["inputs"]==MANIFEST,
            "Wrong run, weights or inputs")
    run.validate(row,c,stage,identity)
    if row["mode"]=="pilot":
        require(set(row["check"])=={"fake","original"} and
                all(0<=x["repeat_delta"]<=d.TOL_CURVE and 0<=x["historical_delta"]<=1
                    for x in row["check"].values()),"Invalid pilot repeat check")
    require(row["seed"]==c["idx"]+(3000 if c["dataset"]=="HiDF" else 4000) and
            row["prob"]>=c["threshold"] and
            max(abs(row[k]-c[k]) for k in ("prob","p_original"))<=d.TOL_P and
            len(row["coverage"])==49 and np.max(np.abs(np.subtract(row["coverage"],c["coverage"])))
            <=d.TOL_COVERAGE,"Prediction, eligibility, seed or coverage mismatch")
    require(same_metrics(row["metrics"],d.summarize_case(stage,row)), "Derived metrics changed")
    if stage=="E12":
        for name,cells,details in d.perturbations(row["coverage"],c["idx"]):
            item = row["scores"][name]
            require(item["cells"]==cells.tolist() and all(item[k]==x for k,x in details.items()) and
                    item["cells_changed"]==int(np.count_nonzero(cells!=row["coverage"])),
                    "Wrong corruption or translation")
            mass = d.mass(cells,row["coverage"])
            require(item["mass"]==mass or (item["mass"] is not None and mass is not None and
                    math.isclose(item["mass"],mass,abs_tol=1e-12)),"Changed localization mass")
            def integrate(key):
                curve = item[key]
                require(len(curve)==21 and all(0<=x<=1 for x in curve),"Invalid blur curve")
                return (sum(curve)-.5*(curve[0]+curve[-1]))/20
            x,z = integrate("blur_fake_curve"),integrate("blur_original_curve")
            require(abs(x-item["blur"])<1e-10 and abs(x-z-item["paired_blur"])<1e-10,
                    "Blur score mismatch")
    else:
        refs = references(c)
        require(row["reference_ids"]==refs, "Wrong reference assignments")
        for score in row["scores"].values():
            require(set(score["alternative_curves"])==set(refs), "Missing alternate curve")
            unique = {}
            for label,name in refs.items():
                x = score["alternative_curves"][label]
                curve = x["curve"]
                require(len(curve)==len(d.FRACTIONS) and all(0<=p<=1 for p in curve) and
                        abs(sum(curve)/len(curve)-x["score"])<=3e-7 and
                        score["alternatives"][label]==x["score"] and 0<=x["residual"]<=d.TOL_RESIDUAL and
                        unique.setdefault(name,x)==x,"Invalid alternate score or residual")
                if "solver" in x:
                    errors = x["fraction_residuals"]
                    require(x["solver"]=="direct_float64" and x["initial_residual"]>d.TOL_RESIDUAL and
                            len(errors)==9 and min(errors)>=0 and max(errors)==x["residual"],
                            "Invalid alternate solver diagnostics")
