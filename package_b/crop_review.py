"""Apply one reviewed E11 input correction in the private runtime only."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

from design import require, sha
import run

MANIFEST = "crop-review.json"
CROP = "crop-replacement.npy"
REVIEW = "18a32fcf8003f23c3ca54a82e92f577a77c1cd6ae1213f51db69faba87f587aa"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_review(root, work):
    """Handle both Kaggle's expanded layout and the saved, intact ZIP."""
    pairs = [(p.read_bytes(), (p.parent/CROP).read_bytes()) for p in root.rglob(MANIFEST)]
    for path in [*root.rglob("trace-b-e11-resume*.zip"), work/"trace-b-e11-resume.zip"]:
        if path.is_file():
            with zipfile.ZipFile(path) as z:
                if MANIFEST in z.namelist():
                    pairs.append((z.read(MANIFEST), z.read(CROP)))
    require(pairs, "Attach the reviewed E11 resume dataset, including both crop files")
    for raw, pixels in pairs:
        require(digest(raw)==REVIEW, "Unexpected crop review manifest")
        require(digest(pixels)==json.loads(raw)["replacement"], "Damaged reviewed crop")
    return pairs[0]


def prepare(root, work, payload, base, cases, dest):
    raw, pixels = read_review(root, work)
    spec = json.loads(raw)
    require(spec["format"]==1 and spec["stage"]=="E11" and spec["bundle"]==run.INPUT,
            "Review is for another cohort")
    name = spec["asset"]
    require(name.startswith("hidf/") and name.endswith("_T16.npy") and
            len(Path(name).parts)==2, "Invalid crop location")
    with zipfile.ZipFile(payload) as bundle:
        require(digest(bundle.read(name))==spec["cached"], "Source crop changed")
    arr = np.load(io.BytesIO(pixels), allow_pickle=False)
    require(arr.shape==(16,224,224,3) and arr.dtype==np.uint8, "Invalid reviewed crop layout")
    source = Path(name).name.removesuffix("_T16.npy")+".mp4"
    affected = []
    for c in cases:
        if c["dataset"]!="HiDF":
            continue
        require(source not in [c["donor"], *c["candidates"]], "Unexpected donor or reference use")
        if c["target"]==source:
            affected.append(c["case"])
            c["reviewed_crop"] = spec["replacement"]
    require(affected and sorted(affected)==spec["cases"], "Review case list changed")
    if base is not None:
        path = base/name
        require(base.resolve() in path.resolve().parents and sha(path)==spec["cached"],
                "Unexpected scratch crop")
        path.write_bytes(pixels)
        require(sha(path)==spec["replacement"], "Scratch crop verification failed")
    (dest/MANIFEST).write_bytes(raw)
    (dest/CROP).write_bytes(pixels)
    return spec


def verify_previous(spec, seen, dest, current):
    """Earlier records must be exactly the approved unaffected set, even after another restart."""
    previous = {}
    for key, checksum in seen.items():
        row = json.loads((dest/"records"/(key+".json")).read_bytes())
        if row["run"]!=current:
            previous[key] = checksum
            require(key not in spec["cases"], "Earlier record uses replaced crop")
        else:
            require(row.get("crop_review")==REVIEW, "Missing crop review provenance")
    data = json.dumps(previous,sort_keys=True,separators=(",",":")).encode()
    require(len(previous)==spec["previous_count"] and digest(data)==spec["previous_sha256"],
            "Earlier verified records missing or changed")


def prioritize(queue, keys):
    return sorted(queue, key=lambda k: k not in keys)
