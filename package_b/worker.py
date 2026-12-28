"""GPU worker for Package B. Only the local private input supplies the detector implementation."""
from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct
from design import (FRACTIONS, METHODS, REFS, TOL_COVERAGE, TOL_CURVE, TOL_P, TOL_RESIDUAL,
                    atomic, mass, perturbations, require, sha, summarize_case)


_live = False


def event(kind, **data):
    if _live:
        print("@E11 " + json.dumps(dict(kind=kind,**data),allow_nan=False),flush=True)


def load_detector(name, base, cache):
    from tracedf import audit
    from tracedf.baselines import load_sbi, load_baseline
    from tracedf.model import load_trace
    path = base / "weights" / (name+".bin")
    if name == "main":
        model = load_trace(str(path), "cuda")[0]
    elif name == "sbi":
        model = load_sbi(str(path), "cuda")
    elif name == "ff_xception":
        model = load_baseline(str(path), "cuda")
    else:
        from tracedf import dfb
        expected = json.loads((base/"dfb.json").read_bytes())
        require(expected["commit"] == dfb.DFB_COMMIT, "DeepfakeBench version mismatch")
        root = str(cache/"public_models")
        files = dfb.fetch(root, (name,))
        require(files["sha256"][name] == expected["sha256"][name], "DeepfakeBench weight mismatch")
        path = Path(files[name])
        model = dfb.load_dfb(name, root, "cuda")
    model.eval().requires_grad_(False)
    adapter = audit.trace_detector if name == "main" else audit.cnn_detector
    return adapter(model, name), sha(path)


def get_pair(case, base, cache):
    from tracedf import ffpp
    from tracedf.data import FaceCropper
    i = case["idx"]
    if case["dataset"] == "HiDF":
        original = real_clip(base, case["target"])
        gen = torch.Generator().manual_seed(5000+i)
        if case["control"] == "paste":
            fake, mask = audit.paste_blend(original, real_clip(base, case["donor"]), gen)
        else:
            fake, mask = audit.local_blend(original, gen)
        cov = audit.mask_coverage(mask)
        seed = 3000+i
    else:
        folder = cache/"ff_cache"
        folder.mkdir(exist_ok=True)
        video = case["video"]
        item = dict(stem=video, path=str(base/"ff"/(video+".mp4")),
                    pristine=str(base/"ff"/(case["target"]+".mp4")),
                    mask=str(base/"ff"/(video+".npz")))
        if not hasattr(get_pair, "cropper"):
            get_pair.cropper = FaceCropper(0.30, 224, None)
        ffpp.crop_item(get_pair.cropper, item, str(folder), 16, with_mask=True, with_pristine=True)
        info = ffpp.pristine_info(str(folder), video)
        require(info and info["status"] == "ok" and info["frames_video"] == case["pristine"]["frames_video"]
                and info["frames_pristine"] == case["pristine"]["frames_pristine"], "Alignment changed")
        require(list(ffpp.mask_frame_counts(str(folder), video)) == case["counts"], "Frame count mismatch")
        mask = ffpp.mask_region(ffpp.load_mask(str(folder), video))
        cov = torch.nn.functional.adaptive_avg_pool2d(torch.as_tensor(mask, dtype=torch.float32)[None, None],
                                                     (7, 7)).flatten().numpy()
        fake = audit.load_clip(str(folder), video, "cuda")
        original = audit.load_clip(str(folder), ffpp.pristine_stem(video), "cuda")
        seed = 4000+i
    err = float(np.max(np.abs(cov-case["coverage"])))
    require(err <= TOL_COVERAGE, f"Edit coverage differs from stored cells by {err}")
    require(fake.shape == original.shape == (1, 16, 3, 224, 224), "Unexpected clip shape")
    return fake, original, cov, seed, err


def real_clip(base, target):
    return audit.load_clip(str(base/"hidf"), Path(target).stem, "cuda")


def prob(det, clip):
    return float(det.scorer(clip)["deployed"][0])


def remove(det, clip, order, seed, label=""):
    """One independent noise stream per clip, reset identically for every order and counterpart."""
    with torch.no_grad():
        _, t, channels, height, width = clip.shape
        pixels = height*width
        count = len(FRACTIONS)
        mean = clip.new_tensor(audit.IMAGENET_MEAN).view(1, 3, 1, 1)
        std = clip.new_tensor(audit.IMAGENET_STD).view(1, 3, 1, 1)
        rank = torch.as_tensor(np.argsort(order), device=clip.device)
        cut = torch.tensor([round(f*pixels) for f in FRACTIONS], device=clip.device)
        kept = rank[None, :] >= cut[:, None]
        known = kept.float().view(count, 1, 1, height, width).expand(-1, t, -1, -1, -1)
        images = (clip[0]*std+mean).repeat(count, 1, 1, 1)
        rng = torch.Generator(device=clip.device).manual_seed(seed)
        filled, residual = audit.road_impute(images, known.reshape(-1, 1, height, width), noise=.01, gen=rng)
        diagnostics = {}
        require(np.isfinite(residual) and residual >= 0, f"Invalid imputation residual {residual}")
        if residual > TOL_RESIDUAL:
            event("fallback",label=label,residual=float(residual))
            if not _live:
                print(f"Retrying {label} with direct ROAD after residual {residual}",flush=True)
            first = float(residual)
            filled, residuals = direct.retry(torch,images[:t],kept,seed)
            residual = max(residuals)
            diagnostics = dict(solver="direct_float64",initial_residual=first,
                               fraction_residuals=residuals)
            event("resolved",label=label,residual=float(residual))
            if not _live:
                print(f"Checked {label} direct ROAD residual {residual}",flush=True)
        require(0 <= residual <= TOL_RESIDUAL, f"Imputation residual {residual}")
        clips = ((filled-mean)/std).view(count, t, channels, height, width)
        probabilities = audit.multi_probs(det.scorer, clips, 1)["deployed"].reshape(-1)
        require(probabilities.size == count and np.isfinite(probabilities).all(), "Invalid probability curve")
        return dict(score=float(probabilities.mean()), curve=probabilities.tolist(),
                    residual=float(residual),**diagnostics)


def filled_score(det, clip, order, canvas):
    """Use the 21 saved blur/restoration budgets including the legacy one-pixel starting point."""
    with torch.no_grad():
        n = clip.shape[-2]*clip.shape[-1]
        rank = torch.as_tensor(np.argsort(order), device=clip.device).reshape(1, 1, 1, *clip.shape[-2:])
        curve = []
        budgets = [max(1, int(i/20*clip.shape[-2]*clip.shape[-1])) for i in range(21)]
        for i in range(0,21,3):
            cuts = torch.tensor(budgets[i:i+3],device=clip.device).view(-1,1,1,1,1)
            batch = torch.where(rank < cuts, canvas, clip)
            curve.extend(det.scorer(batch)["deployed"].reshape(-1).tolist())
        require(len(curve)==21 and budgets[-1]==n,"Wrong fill grid")
        return dict(curve=curve, score=(sum(curve)-.5*(curve[0]+curve[-1]))/20)


def audit_first_order(det, clip, order, seed, curve, previous, repeat):
    started = time.monotonic()
    original = audit.road_deletion_insertion(det.scorer, clip, {"mask":order}, seed=seed, chunk=1)["mask"]
    diff = float(np.max(np.abs(np.subtract(original["deletion_by_fraction"], curve["curve"]))))
    prior = float(np.max(np.abs(np.subtract(previous, curve["curve"]))))
    require(diff <= TOL_CURVE and abs(original["deletion"]-curve["score"]) <= TOL_CURVE,
            f"Deletion-only computation changed the reference curve by {diff}")
    full_seconds = time.monotonic()-started
    again = repeat_seconds = None
    if repeat:
        started = time.monotonic()
        second = remove(det, clip, order, seed)
        repeat_seconds = time.monotonic()-started
        again = float(np.max(np.abs(np.subtract(second["curve"], curve["curve"]))))
        require(again <= TOL_CURVE, "Repeated deletion changed the curve")
    return dict(reference_delta=diff, historical_delta=prior, repeat_delta=again,
                full_seconds=full_seconds, repeat_seconds=repeat_seconds)


def order_digest(order):
    return hashlib.sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest()


def orders_for(det, case, fake, coverage, stage):
    idx = case["idx"]
    seeds = (3000, 6000, 6500) if case["dataset"]=="HiDF" else (4000, 8000, 8500)
    def ordering(key, maps):
        return audit.pixel_orders([key], maps, idx, 224, 224, seeds=seeds)[key]
    if stage == "E12":
        for name, m, info in perturbations(coverage, idx):
            yield name, ordering("mask", {"mask":m}), dict(**info, cells=m.tolist(),
                mass=mass(m, coverage), cells_changed=int(np.count_nonzero(m != coverage)))
        return
    if stage == "E13":
        for name in ("mask", *REFS):
            yield name, ordering(name, {"mask":coverage}), {}
        return
    extras = [k for k in ("saliency","attention") if k in case["maps"]]
    names = [*METHODS, *extras, "center"]
    actual = det.maps_fn(fake, names)
    actual["mask"] = coverage
    for key in ["mask", *names, *REFS]:
        order = ordering(key, actual)
        info = {}
        if key in names:
            m = np.asarray(actual[key], float).reshape(49)
            old = np.asarray(case["maps"][key], float).reshape(49)
            stored = ordering(key, case["maps"])
            previous_ranks = np.argsort(stored)[order]
            delta = [int(np.count_nonzero(previous_ranks[:k] >= k))
                     for k in [round(f*len(order)) for f in FRACTIONS]]
            info = dict(cells=m.tolist(), mass=mass(m, coverage), stored_mass=mass(old, coverage),
                        stored_max_error=float(np.max(np.abs(m-old))),
                        order_changed=not np.array_equal(order, stored), pixels_changed=delta)
        elif key == "mask":
            info = dict(mass=mass(coverage, coverage))
        yield key, order, info


def checked_pair(det, case, base, cache):
    event("phase",step="load and check clip pair")
    fake, original, cov, seed, coverage_error = get_pair(case, base, cache)
    px, pz = prob(det, fake), prob(det, original)
    err = max(abs(px-case["prob"]), abs(pz-case["p_original"]))
    require(err <= TOL_P and px >= case["threshold"],
            f"Prediction mismatch {err} or detection changed. Fake {px} vs {case['prob']}, "
            f"original {pz} vs {case['p_original']}")
    return fake, original, cov, seed, coverage_error, px, pz, err


def evaluate(det, case, base, cache, stage, repeat):
    fake, original, cov, seed, coverage_error, px, pz, err = checked_pair(det, case, base, cache)
    result = dict(case=case["case"], idx=case["idx"], seed=seed, coverage=cov.tolist(),
                  max_coverage_error=coverage_error, prob=px, p_original=pz, prediction_delta=err,
                  scores={}, check={})
    if stage == "E13":
        pool = case["candidates"]
        require(len(set(pool))==5 and not {case["target"],case["donor"]}.intersection(pool)
                and case["nearest"] in pool, "Ineligible reference pool")
        refs = {f"draw{i}":n for i,n in enumerate(pool[:3])}
        refs["nearest"] = case["nearest"]
        result["reference_ids"] = refs
    if stage in ("E11", "pilot", "E12"):
        blur_x, blur_z = audit.fill_canvas(fake,"blur"), audit.fill_canvas(original,"blur")
    event("phase",step="compute explanation maps")
    for index,(key,order,meta) in enumerate(orders_for(det,case,fake,cov,stage),1):
        start = time.monotonic()
        label = case["case"]+" "+key
        progress = dict(order=key,index=index,total=len(case["maps"])+4)
        event("phase",step="fake ROAD",**progress)
        x = remove(det, fake, order, seed, label+" fake")
        event("phase",step="original ROAD",**progress)
        z = remove(det, original, order, seed, label+" original")
        row = dict(**meta, road_seconds=time.monotonic()-start, order=order_digest(order), fake=x, original=z,
                   ordinary=x["score"], paired=x["score"]-z["score"])
        if key == "mask" and stage == "pilot":
            for which, clip, value in (("fake", fake, x), ("original", original, z)):
                check = audit_first_order(det, clip, order, seed, value, case["mask_"+which], repeat)
                result["check"][which] = check
                require(check["historical_delta"] <= TOL_P, f"{which} mask curve differs from saved run")
        if stage=="E12" or (stage in ("E11", "pilot") and key not in ("mask", *REFS)):
            event("phase",step="blur and restoration",**progress)
            bx = filled_score(det, fake, order, blur_x)
            bz = filled_score(det, original, order, blur_z)
            row.update(blur=bx["score"], paired_blur=bx["score"]-bz["score"],
                       blur_fake_curve=bx["curve"], blur_original_curve=bz["curve"])
            if stage!="E12":
                restore = filled_score(det, fake, order, original)
                row.update(restore=restore["score"],restoration_curve=restore["curve"])
        if stage == "E13":
            done = {}
            for n in dict.fromkeys(refs.values()):
                done[n] = remove(det, real_clip(base, n), order, seed, label+" alternative")
            row["alternative_curves"] = {k:done[n] for k,n in refs.items()}
            row["alternatives"] = {k:done[n]["score"] for k,n in refs.items()}
        row["seconds"] = time.monotonic()-start
        result["scores"][key] = row
    result["metrics"] = summarize_case(stage, result)
    return result


def main(job):
    global torch, audit, _live
    _live = job.get("live",False)
    event("phase",step="import dependencies")
    base, cache = Path(job["base"]), Path(job["cache"])
    sys.path.insert(0, str(base/"engine"))
    sys.path.insert(0, job["packages"])
    import torch
    from tracedf import audit
    import cv2
    import timm
    import torchvision
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(13031)
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.is_available(), "A CUDA device is required")
    require(tuple(audit.ROAD_FRACTIONS)==FRACTIONS, "Unexpected fraction grid")
    stage = job["stage"]
    import scipy
    event("phase",step="check ROAD and noise replay")
    check = direct.smoke_test(torch,audit)
    if not _live:
        print("ROAD fallback self-test passed",check,flush=True)
    info = dict(gpu=torch.cuda.get_device_name(0), device=os.environ["CUDA_VISIBLE_DEVICES"],
                python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                timm=timm.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
                cv2=cv2.__version__, fractions=FRACTIONS, scipy=scipy.__version__,
                direct_check=check, revision=job["revision"])
    dest = Path(job["dest"])
    cases = {c["case"]:c for c in json.loads((base/"cases.json").read_bytes())}
    cache.mkdir(exist_ok=True)
    model = None
    event("ready",device=info["gpu"],test=check)
    probe = job.get("probe",False)
    checks = {}
    queue = (line.strip() for line in sys.stdin) if _live else job["keys"]
    for key in queue:
        if not key or (not _live and time.time() >= job["deadline"]) or (dest/"STOP").exists():
            break
        c = cases[key]
        start = time.monotonic()
        try:
            if c["detector"] != model:
                event("phase",step="load detector "+c["detector"])
                if model is not None:
                    del det
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                model = c["detector"]
                det, weight = load_detector(model, base, cache)
            setup = time.monotonic()-start
            spec = job.get("review")
            reviewed = spec and key in spec["cases"]
            if reviewed:
                require(sha(base/spec["asset"])==spec["replacement"], "Crop changed before scoring")
            if probe:
                require(reviewed, "Unexpected probe case")
                with torch.no_grad():
                    _, _, _, _, cov, px, pz, err = checked_pair(det,c,base,cache)
                checks[key] = dict(fake=px,original=pz,prediction_delta=err,
                                   coverage_delta=cov,weight=weight,crop_sha256=spec["replacement"])
                print(f"GPU input check {key} passed | prediction {err:.4g} | coverage {cov:.4g}",flush=True)
                continue
            torch.cuda.reset_peak_memory_stats()
            row = evaluate(det, c, base, cache, stage, key in job["repeat"])
            if spec:
                row["crop_review"] = job["crop_review"]
                if reviewed:
                    row["crop_sha256"] = spec["replacement"]
            torch.cuda.synchronize()
            row.update(stage=stage, run=job["run"], detector=model, control=c["control"],
                       method=c["method"], group=c["group"], environment=info, weight=weight,
                       operator_setup=setup, seconds=time.monotonic()-start,
                       peak_bytes=torch.cuda.max_memory_allocated())
            if _live:
                event("phase",step="validate record")
                from run import validate
                validate(row,c,stage,job["run"])
            atomic(dest/"records"/(key+".json"), row)
            if _live:
                event("done",case=key,seconds=row["seconds"],peak=row["peak_bytes"])
            else:
                print(f"GPU {info['device']} {key} OK {row['seconds']:.1f}s", flush=True)
        except Exception:
            if _live:
                event("error",case=key,error=traceback.format_exc())
            else:
                atomic(dest/("error_"+key+".json"), dict(case=key, error=traceback.format_exc()))
                (dest/"STOP").touch()
            raise

    if probe:
        require(set(checks)==set(job["review"]["cases"]), "Incomplete GPU input check")
        atomic(dest/"gpu-check.json",dict(environment=info,checks=checks,review=job["crop_review"]))


if __name__=="__main__":
    main(json.loads(Path(sys.argv[1]).read_bytes()))
