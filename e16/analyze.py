"""Post hoc E16 sensitivity analysis of mask-minus-reference ROAD deletion scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

REFERENCES = ("pixels", "grid", "scrambled")
DRAWS = 10_000
SEED = 0
MIN_GROUPS = 20


def components(rows):
    """Connect all recorded target and donor videos before any filtering."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        a = find(r["target"])
        if r["donor"] is not None:
            b = find(r["donor"])
            parent[b] = a
    return {key: find(key) for key in parent}


def group_ids(labels):
    order = {}
    return np.array([order.setdefault(k, len(order)) for k in labels], dtype=int)


def resample(x, labels, draws=DRAWS):
    """Sample groups in order of first appearance. All endpoints share each draw."""
    g = group_ids(labels)
    counts = np.bincount(g)
    sums = np.zeros((len(counts), x.shape[1]))
    np.add.at(sums, g, x)
    rng = np.random.default_rng(SEED)
    means = np.empty((draws, x.shape[1]))
    for start in range(0, draws, 500):
        stop = min(start + 500, draws)
        idx = rng.integers(len(counts), size=(stop-start, len(counts)))
        means[start:stop] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]
    return np.percentile(means, [2.5, 97.5], axis=0)


def contrast(a):
    return a[:, :1] - a[:, 1:]


def describe_group(labels):
    sizes = np.bincount(group_ids(labels))
    return dict(groups=len(sizes), max_size=int(sizes.max(initial=0)),
                effective_groups=len(labels)**2 / int(sizes @ sizes) if len(sizes) else 0)


def stats(rows, graph, matched, meta, outputs, history_only):
    n = len(rows)
    names = ("aligned", "paired", "change") if matched else ("ordinary",)
    if n:
        x = contrast(np.array([r["fake"] for r in rows], dtype=float))
        values = x
        if matched:
            z = contrast(np.array([r["original"] for r in rows], dtype=float))
            y = x - z
            values = np.column_stack((x, y, y-x))
            if n > 1:
                for i, ref in enumerate(REFERENCES):
                    vx, vz, vy = np.var([x[:, i], z[:, i], y[:, i]], axis=1, ddof=1)
                    cov = np.cov(x[:, i], z[:, i], ddof=1)[0, 1]
                    residual = vy - vx - (vz - 2*cov)
                    if abs(residual) > 1e-12:
                        raise ArithmeticError("Paired variance identity")
                    outputs["variance"].append(dict(**meta, reference=ref, n=n, var_fake=vx,
                        var_original=vz, cov=cov, var_paired=vy, change=vy-vx, residual=residual))
        if not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite score")
    targets = [r["target"] for r in rows]
    cache = {}
    for grouping, labels in (("clip", list(range(n))), ("target", targets),
                             ("component", [graph[k] for k in targets])):
        if history_only and grouping != "clip":
            continue
        # Preserve the original unpaired shard order for the historical clip
        # bootstrap only. Keep the same source order for all new comparisons.
        order = None
        if grouping == "clip" and not matched and meta["operating_point"] == "historical":
            order = sorted(range(n), key=lambda i: rows[i].get("ordinary_rank", i))
        info = describe_group(labels)
        limits = None
        if info["groups"] >= MIN_GROUPS:
            key = (tuple(group_ids(labels)), tuple(order) if order is not None else None)
            if key not in cache:
                cache[key] = resample(values if order is None else values[order], labels)
            limits = cache[key]
        for j, name in enumerate(names):
            start = 3*j
            decision = "sparse"
            if limits is not None:
                lo, hi = limits[:, start:start+3]
                decision = ("all" if max(hi) < 0 else "spatial" if max(hi[1:]) < 0 else "other")
            summary = dict(**meta, grouping=grouping, score=name, n=n, **info)
            if name != "change":
                outputs["verdicts"].append(dict(**summary, verdict=decision))
            for k, ref in enumerate(REFERENCES):
                col = values[:, start+k] if n else None
                direction = "sparse"
                if limits is not None:
                    direction = "negative" if hi[k] < 0 else "positive" if lo[k] > 0 else "uncertain"
                outputs["contrasts"].append(dict(**summary, reference=ref,
                    mean=float(col.mean()) if n else None, lo=lo[k] if limits is not None else None,
                    hi=hi[k] if limits is not None else None, direction=direction,
                    win_share=float((col < 0).mean()) if n else None,
                    ties=int((col == 0).sum()) if n else None))


def analyze_group(group, outputs, history_only=False):
    data = group["rows"]
    graph = components(data)
    historical = group["cut"]
    levels = [("historical", historical)]
    if not history_only:
        levels.extend([("unfiltered", None), ("p25", .25), ("p50", .50), ("p75", .75)])
    for label, cut in levels:
        strata = [group["control"]]
        if not history_only and label == "historical" and group["dataset"] == "FF++":
            strata += sorted({r["method"] for r in data})
        for method in strata:
            meta = dict(dataset=group["dataset"], detector=group["detector"],
                        method=method, operating_point=label, threshold=cut)
            rows = [r for r in data if method == "all" or r["method"] == method]
            valid = [r for r in rows if r["mask"] == "ok"]
            det = [r for r in valid if cut is None or r["prob"] >= cut]
            pairs = [r for r in det if r["status"] == "ok"]
            donors = [r["donor"] for r in rows if r["donor"] is not None]
            targets = {r["target"] for r in rows}
            flow = dict(**meta, sampled=len(rows), targets=len(targets), donors=len(set(donors)),
                        donor_reuses=len(donors)-len(set(donors)), both_roles=len(targets & set(donors)),
                        frame_mismatch=sum(r["mask"] == "frames" for r in rows),
                        small_area=sum(r["mask"] == "area" for r in rows), valid=len(valid),
                        below_cut=len(valid)-len(det), retained=len(det), aligned=len(pairs),
                        paired_targets=len({r["target"] for r in pairs}),
                        paired_components=len({graph[r["target"]] for r in pairs}))
            for stage, selected in (("valid", valid), ("retained", det)):
                for reason in ("ok", "short", "size", "misaligned"):
                    flow[f"{stage}_{reason}"] = sum(r["status"] == reason for r in selected)
            if len(pairs) + sum(flow[f"retained_{r}"] for r in ("size", "short", "misaligned")) != len(det):
                raise ValueError("Unclassified exclusion")
            outputs["flow"].append(flow)
            stats(det, graph, False, meta, outputs, history_only)
            stats(pairs, graph, True, meta, outputs, history_only)
            if pairs:
                all_scores = contrast(np.array([r["fake"] for r in det])).mean(axis=0)
                subset = contrast(np.array([r["fake"] for r in pairs])).mean(axis=0)
                for ref, d in zip(REFERENCES, subset-all_scores):
                    outputs["selection"].append(dict(**meta, reference=ref, n_all=len(det),
                                                      n_matched=len(pairs), shift=d))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(source, dest, history_only=False):
    payload = json.loads(source.read_bytes())
    if payload["schema"] != 1 or len(payload["groups"]) != 11:
        raise ValueError("Expected E16 schema 1 and 11 cohorts")
    keys = set()
    outputs = {name: [] for name in ("flow", "contrasts", "verdicts", "variance", "selection")}
    for group in payload["groups"]:
        key = (group["dataset"], group["detector"], group["control"])
        if key in keys:
            raise ValueError("Duplicate cohort")
        keys.add(key)
        seen = set()
        for r in group["rows"]:
            rowkey = (r["target"], r["method"], r["donor"])
            if rowkey in seen or (r["status"] == "ok") != (r["original"] is not None):
                raise ValueError("Duplicate clip or inconsistent alignment")
            seen.add(rowkey)
        analyze_group(group, outputs, history_only)
    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(analysis="E16 post hoc", numpy=np.__version__, python=platform.python_version(),
                    seed=SEED, draws=DRAWS, minimum_groups=MIN_GROUPS, historical_only=history_only,
                    input_sha256=digest(source), code_sha256=digest(Path(__file__)),
                    preparation_sha256=digest(Path(__file__).with_name("prepare.py")), outputs={})
    for name, rows in outputs.items():
        path = dest / (name+".csv")
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        manifest["outputs"][path.name] = digest(path)
    (dest / "run.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("E16", len(outputs["flow"]), "cohort settings.", len(outputs["contrasts"]), "contrast rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()
    run(args.records, args.out, args.historical_only)
