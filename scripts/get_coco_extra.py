"""Download N extra COCO images for distillation (no labels used, only images and, for the mask loss, prompt locations).

They are val2017 images NOT in our 500-image subset (so the evaluation stays clean), listed in
data/coco/extra_ids.json. The same official host is used; val2017 was chosen instead of train2017
to avoid downloading the 253 MB annotation archive just to list train filenames.

usage (from the project root, after get_coco_subset.py):
    python scripts/get_coco_extra.py [N=2000]
"""
import json, random, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
EXTRA_IDS = "data/coco/extra_ids.json"
EXTRA_IMAGES = "data/coco/extra"

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
d = json.load(open(COCO_ANNOTATIONS))
sub = set(json.load(open(SUBSET_IDS)))
rest = sorted(i["id"] for i in d["images"] if i["id"] not in sub)
names = {i["id"]: i["file_name"] for i in d["images"]}
random.Random(1).shuffle(rest)
pick = sorted(rest[:N])
json.dump(pick, open(EXTRA_IDS, "w"))
os.makedirs(EXTRA_IMAGES, exist_ok=True)


def get(i):
    f = names[i]
    dst = f"{EXTRA_IMAGES}/{f}"
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{f}", dst)


with ThreadPoolExecutor(6) as ex:
    list(ex.map(get, pick))
print("done", len(pick))
