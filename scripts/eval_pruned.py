"""COCO mask quality (400 held-out images, fp32 on the Mac) of a retrained pruned encoder checkpoint.

The checkpoint's encoder ({"encoder": module}, BN-folded) replaces the original image encoder,
then eval.run scores box / click prompts. One JSON row is appended to
outputs/pruning/mask_results.jsonl.

usage (from the project root):
    python scripts/eval_pruned.py ckpt_path|orig label
env: RES (512; input resolution)
"""
import os
os.makedirs("outputs/pruning", exist_ok=True)
import sys, time

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import os, numpy as np, torch
from pycocotools.coco import COCO
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
import eval as E
from modlib import *

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"
RESULTS_JSONL = "outputs/pruning/mask_results.jsonl"

path, label = sys.argv[1], sys.argv[2]
t0 = time.time()
dev = "mps"
RES = int(os.environ.get("RES", "512"))
m = load_folded("cpu")
if path != "orig":
    m.image_encoder = torch.load(path, weights_only=False)["encoder"]
m = m.to(dev).eval()
m.transform = make_tf(RES)
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:]
pred = EfficientViTSamPredictor(m)
with torch.no_grad():
    rec, bg, te, td = E.run(pred, coco, ids, COCO_IMAGES, np.random.default_rng(0))
S = E.summarize(rec)
r = {"label": label, "res": RES, "params_M": n_params(m) / 1e6, **{k: round(float(S[k]["mIoU"]), 2) for k in ("box", "pt_center_multi", "pt_center", "pt_random")}, "minutes": round((time.time() - t0) / 60, 1)}
open(RESULTS_JSONL, "a").write(json.dumps(r) + "\n")
print(r, flush=True)
