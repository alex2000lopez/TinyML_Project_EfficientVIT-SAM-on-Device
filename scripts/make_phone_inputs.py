"""Preprocess N held-out COCO images (ids[100:100+N]) at resolution R into one raw float32 file.

This is the input of the phone batch encoder (bench_batch, not included) and of run_onnx_batch.py:
N x 3 x R x R normalized images back to back (in400.f32 for the 400 evaluation images).

usage (from the project root):
    python scripts/make_phone_inputs.py R N out.f32
"""
import sys, json

sys.path.insert(0, "scripts")
import numpy as np, torch
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

R, N = int(sys.argv[1]), int(sys.argv[2])
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:100 + N]
tf = make_tf(R)
with open(sys.argv[3], "wb") as f:
    for i in ids:
        f.write(tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).float().numpy().astype(np.float32).tobytes())
print("wrote", N, "images at", R)
