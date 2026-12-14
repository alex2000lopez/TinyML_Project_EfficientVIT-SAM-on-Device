"""Download a fixed random subset of COCO val2017 images (seed 0) and list them in data/coco/subset_ids.json.

Every COCO number in the project uses this list: ids[:100] are the training core / calibration
images and ids[100:500] are the 400 held-out evaluation images. Only images with at least one
non-crowd annotation are eligible. Needs data/coco/annotations/instances_val2017.json first.

usage (from the project root):
    python scripts/get_coco_subset.py [N=500]
"""
import json, random, os, sys, urllib.request
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
coco = COCO(COCO_ANNOTATIONS)
ids = sorted(i for i in coco.getImgIds() if coco.getAnnIds(imgIds=i, iscrowd=False))
random.Random(0).shuffle(ids)
ids = sorted(ids[:N])
json.dump(ids, open(SUBSET_IDS, "w"))
os.makedirs(COCO_IMAGES, exist_ok=True)
for k, i in enumerate(ids):
    f = coco.imgs[i]["file_name"]
    dst = f"{COCO_IMAGES}/{f}"
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{f}", dst)
    if k % 100 == 0:
        print(k, flush=True)
print("done", len(ids))
