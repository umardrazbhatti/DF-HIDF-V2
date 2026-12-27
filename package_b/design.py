"""Package B definitions shared by the GPU worker and the independent CPU analysis."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STAGES = ("pilot", "E11", "E12", "E13")
METHODS = ("gradcam", "gradient", "ig", "occlusion")
REFS = ("random", "random_cells", "mask_scrambled")
FRACTIONS = tuple(i/10 for i in range(1, 10))
LEVELS = (0, 10, 25, 50, 75, 100)
REPEATS = (0, 1)
SHIFT = ((0, 1), (0, -1), (1, 0), (-1, 0), (0, 2), (0, -2), (2, 0), (-2, 0))
POLICY = "b1"
TOL_P = 5e-4
TOL_CURVE = 1e-4
TOL_COVERAGE = 2e-6
TOL_RESIDUAL = 1.1e-6


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
        return h.hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def selected(cases, stage, models=None):
    require(stage in STAGES, "Invalid stage")
    rows = [c for c in cases if (not models or c["detector"] in models)
            and (stage == "pilot" and c["pilot"] or stage == "E11" and not c["pilot"]
                 or stage == "E12" and c["e12"] or stage == "E13" and c["dataset"] == "HiDF")]
    require(rows and len({c["case"] for c in rows}) == len(rows), "Empty or duplicate case list")
    return rows


def rank(x):
    a = np.asarray(x, float)
    require(a.ndim == 1 and np.isfinite(a).all(), "Invalid ranks")
    # Midranks with exact ties. The additive offset drops out in correlation.
    return (a[:, None] > a).sum(1) + .5 * (a[:, None] == a).sum(1)


def spearman(x, y):
    if len(x) < 3 or len(x) != len(y):
        return None
    a, b = rank(x), rank(y)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def mass(cells, coverage):
    a = np.maximum(np.asarray(cells, float).reshape(49), 0)
    b = np.asarray(coverage, float).reshape(49)
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite map")
    return float(a @ b / a.sum()) if a.sum() > 0 else None


def perturbations(cov, index):
    """Nested selection of locations, histogram-preserving cyclic permutation, then translations."""
    base = np.asarray(cov, float).reshape(49)
    yield "base", base, dict(family="base", level=0, repeat=-1)
    for repeat in REPEATS:
        order = np.random.default_rng([12032, index, repeat]).permutation(49)
        for level in LEVELS[1:]:
            loc = order[:round(49*level/100)]
            x = base.copy()
            x[loc] = base[np.roll(loc, 1)]
            yield f"shuffle{repeat}_{level}", x, dict(family="shuffle", repeat=repeat, level=level)
    for i, (dy, dx) in enumerate(SHIFT):
        moved = np.roll(base.reshape(7, 7), (dy, dx), axis=(0, 1)).reshape(-1)
        yield f"shift{i}", moved, dict(family="shift", repeat=i % 4, level=abs(dx)+abs(dy), dx=dx, dy=dy)


def within_clip(rows, keys):
    """Correlate edit mass with negative score, using identical maps in every comparison."""
    valid = [r for r in rows if r["mass"] is not None and all(r.get(k) is not None for k in keys)]
    ans = {"n": len(valid)}
    for key in keys:
        ans[key] = spearman([r["mass"] for r in valid], [-r[key] for r in valid])
    return ans


def summarize_case(stage, result):
    maps = result["scores"]
    if stage in ("pilot", "E11"):
        common = [maps[k] for k in METHODS]
        cols = ("ordinary", "paired", "blur", "paired_blur", "restore")
        scores = within_clip(common, cols)
        scores["distinct"] = len({r["order"] for r in common if r["mass"] is not None})
        if scores["distinct"] < 3:
            scores.update(dict.fromkeys(cols))
        scores["maps"] = [k for k in METHODS if maps[k]["mass"] is not None]
        scores["delta"] = None
        if scores["distinct"] >= 3 and scores["ordinary"] is not None and scores["paired"] is not None:
            scores["delta"] = scores["paired"] - scores["ordinary"]
        scores["center_mass"] = maps["center"]["mass"]
        return scores
    if stage == "E12":
        stats = {}
        for family, reps in [("shuffle", REPEATS), ("shift", range(4))]:
            vals = []
            for rep in reps:
                block = [maps["base"]] + [r for r in maps.values()
                                            if r["family"] == family and r["repeat"] == rep]
                block.sort(key=lambda r:r["level"])
                evidence = [r for r in block if r["mass"] is not None]
                s = within_clip(evidence, ("ordinary", "paired", "paired_blur"))
                for col in ("ordinary","paired","paired_blur"):
                    pairs = [(b["mass"]-a["mass"], a[col]-b[col])
                             for i,a in enumerate(evidence) for b in evidence[i+1:]]
                    s[col+"_reversals"] = sum(int(x*y < 0) for x,y in pairs)
                    s[col+"_ties"] = sum(int(x*y == 0) for x,y in pairs)
                    s["comparisons"] = len(pairs)
                vals.append(s)
            stats[family] = vals
        return stats
    require(stage == "E13", "Unexpected stage")
    ans = {}
    for ref in REFS:
        x, y = maps["mask"], maps[ref]
        plain = x["ordinary"]-y["ordinary"]
        actual = x["paired"]-y["paired"]
        alt = {k:plain-(x["alternatives"][k]-y["alternatives"][k])
               for k in x["alternatives"]}
        mean = float(np.mean([alt[f"draw{i}"] for i in range(3)]))
        ans[ref] = dict(ordinary=plain, paired=actual, random_mean=mean,
                        change=actual-mean, **alt)
    return ans
