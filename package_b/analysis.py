"""Clip-weighted estimates with whole-source resampling. No pilot inference."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from design import METHODS, REFS, require, summarize_case


def measurements(stage, row):
    m = summarize_case(stage, row)
    if stage == "E11":
        out = {k:m[k] for k in ("delta", "center_mass", "n", "distinct")}
        for method in METHODS:
            out[method+"_usable"] = float(method in m["maps"])
        for key in ("paired", "ordinary", "blur", "paired_blur", "restore"):
            out[key] = m[key] if m["delta"] is not None else None
            if key not in ("paired","ordinary"):
                out["paired_minus_"+key] = (m["paired"]-m[key] if out[key] is not None else None)
        return out
    if stage == "E12":
        out = {}
        for kind, reps in m.items():
            valid = [r for r in reps if r["ordinary"] is not None and r["paired"] is not None]
            out[kind+"_valid_repeats"] = len(valid)
            matched = [r for r in valid if r["paired_blur"] is not None]
            out[kind+"_blur_valid_repeats"] = len(matched)
            out[kind+"_paired_minus_paired_blur"] = (float(np.mean([r["paired"]-r["paired_blur"]
                                                        for r in matched])) if matched else None)
            for k in ("paired", "ordinary","paired_blur"):
                subset = matched if k=="paired_blur" else valid
                out[kind+"_"+k] = float(np.mean([r[k] for r in subset])) if subset else None
                total = sum(r["comparisons"] for r in reps)
                for name in ("ties","reversals"):
                    out[f"{kind}_{k}_{name}"] = (sum(r[k+"_"+name] for r in reps)/total if total else None)
            out[kind+"_delta"] = out[kind+"_paired"]-out[kind+"_ordinary"] if valid else None
        levels = defaultdict(list)
        for v in row["scores"].values():
            levels[f"{v['family']}_{v['level']}"].append(v)
        for label, items in levels.items():
            for k in ("mass","cells_changed","ordinary","paired","paired_blur"):
                vals = [r[k] for r in items if r[k] is not None]
                out[label+"_"+k] = float(np.mean(vals)) if vals else None
        return out
    require(stage=="E13", "No inference on pilot data")
    out = {}
    for ref, vals in m.items():
        for key, value in vals.items():
            out[ref+"_"+key] = value
        for key in ("nearest","ordinary"):
            out[ref+"_correct_minus_"+key] = vals["paired"] - vals[key]
    return out


def estimates(samples, draws=10000):
    """Rows are (source ID, metric dictionary). Resample observed groups for each usable subset."""
    n = len(samples)
    fields = sorted(set().union(*(s.keys() for _,s in samples)))
    by_subset = defaultdict(list)
    for key in fields:
        by_subset[tuple(i for i,(_,s) in enumerate(samples) if s.get(key) is not None)].append(key)
    results = {}
    for ix, keys in by_subset.items():
        labels = [samples[i][0] for i in ix]
        _, inverse = np.unique(labels,return_inverse=True)
        size = np.bincount(inverse)
        g = len(size)
        x = np.array([[samples[i][1][k] for k in keys] for i in ix], float)
        require(np.isfinite(x).all(), "Invalid scientific measurement")
        if len(ix):
            point = x.mean(0)
        if g>=20:
            sums = np.zeros((g,len(keys)))
            np.add.at(sums,inverse,x)
            rng = np.random.default_rng(0)
            simulation = np.empty((draws,len(keys)))
            for i in range(0, draws, 256):
                b = min(draws-i,256)
                index = rng.integers(0,g,size=(b,g)) + np.arange(b)[:,None]*g
                w = np.bincount(index.ravel(), minlength=b*g).reshape(b,g)
                simulation[i:i+b] = (w@sums)/(w@size)[:,None]
            low,high = np.percentile(simulation,[2.5,97.5],axis=0)
        for j,k in enumerate(keys):
            interval = [float(low[j]),float(high[j])] if g>=20 else None
            results[k] = dict(n=len(ix), groups=g, excluded=n-len(ix),
                              estimate=float(point[j]) if ix else None, ci95=interval)
            if k=="delta":
                results[k]["precision_target_met"] = bool(interval and (interval[1]-interval[0])<=.20)
    return results


def summary(stage, cases, dest):
    groups = defaultdict(list)
    checks = []
    for c in cases:
        row = json.loads((Path(dest)/"records"/(c["case"]+".json")).read_bytes())
        require(row["stage"]==stage and row["case"]==c["case"], "Mismatched case")
        if stage=="pilot":
            checks.append(dict(case=c["case"], seconds=row["seconds"], setup=row["operator_setup"],
                               peak_bytes=row["peak_bytes"], checks=row["check"], gpu=row["environment"]["gpu"],
                               changed={k:v["pixels_changed"] for k,v in row["scores"].items()
                                        if "pixels_changed" in v}, prediction_delta=row["prediction_delta"],
                               max_residual=max(s[t]["residual"] for s in row["scores"].values()
                                                for t in ("fake","original"))))
        else:
            label = c["detector"]+"/"+c["control"]
            group = c["block"] if stage=="E13" else c["group"]
            groups[label].append((group,measurements(stage,row)))
    if stage=="pilot":
        return dict(stage=stage, cases=checks, scope="Engineering checks only")
    return dict(stage=stage, cases=len(cases), draws=10000, seed=0, numpy=np.__version__,
                interval="Marginal percentile, whole groups, withheld below 20 usable groups",
                results={label:estimates(rows) for label,rows in groups.items()})
