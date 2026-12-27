"""Join saved ROAD scores to their original clips. No video decoding or model imports."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

import numpy as np

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
REFS = ("random", "random_cells", "mask_scrambled")
DETECTORS = ("ucf", "f3net", "recce", "ffd", "core", "spsl", "ff_xception")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(rows):
    keyed = {}
    for row in rows:
        key = row["video"]
        check(key and key not in keyed, f"Duplicate or missing key {key}")
        keyed[key] = row
    return keyed


def get_rows(folder, pattern, files):
    paths = sorted(folder.glob(pattern))
    check(paths, f"Missing {pattern}")
    rows = []
    for p in paths:
        files[p.relative_to(folder.parent).as_posix()] = digest(p)
        with p.open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return unique(rows)


def threshold(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    p = np.array([float(r["prob"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    check(set(y) == {0, 1} and np.isfinite(p).all(), "Validation inputs")
    cuts = np.unique(p)[::-1]
    scores = [((p[y == 1] >= t).mean() + 1 - (p[y == 0] >= t).mean()) for t in cuts]
    return float(cuts[np.argmax(scores)])


def extract(side):
    scores = [float(side["road"][o]["deletion"]) for o in ("mask", *REFS)]
    check(all(math.isfinite(x) and 0 <= x <= 1 for x in scores), "Invalid deletion score")
    return scores


def hidf(root, files):
    lines = (root / "hidf_test.txt").read_text(encoding="utf-8").splitlines()
    rows = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    targets = {i: Path(name).name for i, (name, label) in enumerate(rows) if label == "0"}
    check(len(targets) == len(set(targets.values())), "Duplicate real clip")
    groups = []
    membership = None
    for model in ("main", "sbi"):
        cut = threshold(root / "validation.csv") if model == "main" else 0.5
        pristine = get_rows(root / "original", f"pristine_{model}_shard*.jsonl", files)
        check(len(pristine) == 200, "HiDF cohort size")
        if membership is None:
            membership = set(pristine)
        check(set(pristine) == membership, "Detector cohort mismatch")
        for tag in ("selfblend", "paste"):
            fake = get_rows(root / "synthetic", f"road_{tag}_{model}*.jsonl", files)
            check(fake.keys() == pristine.keys(), "HiDF join mismatch")
            order = {key: rank for rank, key in enumerate(fake)}
            cohort = []
            for key, orig in pristine.items():
                x = fake[key]
                idx = orig["index"]
                check(idx == x["index"] and targets[idx] == key, "HiDF index mismatch")
                donor = None
                if tag == "paste":
                    others = [name for i, name in targets.items() if i != idx]
                    donor = others[np.random.default_rng(7000 + idx).integers(len(others))]
                    check(donor == orig["source"] == x["source"], "HiDF paste donor mismatch")
                check(x["p_fake"] == orig[tag]["p"] and x["p_real"] == orig["real"]["p"],
                      "HiDF unperturbed predictions differ")
                check(x["mask_area"] == orig["mask_area"], "HiDF mask area mismatch")
                cohort.append(dict(target=key, donor=donor, method=tag, status="ok",
                                   mask="ok", ordinary_rank=order[key], prob=x["p_fake"], fake=extract(x),
                                   original=extract(orig["real"])))
            groups.append(dict(dataset="HiDF", detector=model, control=tag, cut=cut, rows=cohort))
    return groups


def official_sample(pairs):
    ids = [i for pair in pairs for i in pair]
    check(len(set(ids)) == len(ids) == 140, "Expected disjoint official FF++ test pairs")
    sample = {}
    for k, method in enumerate(METHODS):
        clips = {f"ff{method}__{a}_{b}": (a, b, method, 140 + 140*k + 2*j + side)
                 for j, pair in enumerate(pairs) for side, (a, b) in enumerate((pair, pair[::-1]))}
        names = sorted(clips)
        for i in np.random.default_rng([11, k]).choice(len(names), 35, replace=False):
            sample[names[i]] = clips[names[i]]
    return sample


def ffpp(root, files):
    sample = official_sample(json.loads((root / "test_pairs.json").read_bytes()))
    groups = []
    common = {}
    for model in DETECTORS:
        ours = model == "ff_xception"
        cut = json.loads((root / "xception.json").read_bytes())["threshold"] if ours else 0.5
        road = get_rows(root / "road", f"road_{model}_shard*.jsonl", files)
        prefix = "mask_xception_pristine" if ours else f"dfb_{model}"
        prior = get_rows(root / "mask", f"{prefix}_shard*.jsonl", files)
        check(road.keys() == prior.keys() == sample.keys(), "FF++ sampled cohort mismatch")
        cohort = []
        for key, x in road.items():
            target, donor, method, idx = sample[key]
            other = prior[key]
            check(idx == x["index"] and x["method"] == method, "FF++ split index mismatch")
            for field in ("index", "method", "frame_counts", "mask_area", "pristine_info"):
                check(x[field] == other[field], f"FF++ repeated {field} mismatch")
            check(abs(x["p_fake"] - other["p_fake"]) <= 1e-6 and
                  (x["p_fake"] >= cut) == (other["p_fake"] >= cut), "FF++ detection mismatch")
            info = x["pristine_info"]
            status = info["status"]
            check(status in {"ok", "short", "size", "misaligned"}, "Unknown alignment")
            check((status == "ok") == bool(x.get("real")) == bool(other.get("real")),
                  "FF++ availability mismatch")
            check((status != "ok") == bool(x.get("pristine_excluded")), "Exclusion flag")
            if status == "ok":
                check(0 <= info["mad"] <= 10, "Alignment threshold")
            a, b = x["frame_counts"]
            reason = "frames" if a != b else ("area" if x["mask_area"] < 0.01 else "ok")
            attrs = (a, b, x["mask_area"], info)
            check(common.setdefault(key, attrs) == attrs, "Cross-detector mask or alignment drift")
            cohort.append(dict(target=target, donor=donor, method=method, status=status,
                               mask=reason, prob=x["p_fake"], fake=extract(x),
                               original=extract(x["real"]) if status == "ok" else None))
        groups.append(dict(dataset="FF++", detector=model, control="all", cut=cut, rows=cohort))
    return groups


def prepare(root, out):
    files = {p: digest(root / p) for p in ("test_pairs.json", "hidf_test.txt", "validation.csv",
                                           "xception.json")}
    groups = hidf(root, files) + ffpp(root, files)
    for group in groups:
        check(0 <= group["cut"] <= 1, "Bad threshold")
        check(all(0 <= r["prob"] <= 1 for r in group["rows"]), "Probability out of range")
    out.mkdir(parents=True, exist_ok=False)
    payload = dict(schema=1, source_hashes=files, groups=groups)
    path = out / "records.json"
    path.write_text(json.dumps(payload, allow_nan=False, sort_keys=True), encoding="utf-8")
    print("Validated", len(files), "files,", len(groups), "cohorts,", digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.inputs, args.out)
