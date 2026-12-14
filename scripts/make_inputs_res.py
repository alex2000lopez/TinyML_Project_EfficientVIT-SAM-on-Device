"""Held-out inputs (subset ids[100:500]) at input resolution R, for the resolution study.

Writes to ~/tinyml_work:
  in400_R.f32       normalized NCHW float32 (unfused models, run_onnx_batch.py)
  in400_rgba_R.u8   uint8 RGBA pixels (fused models), and in100_rgba_R.u8 (first 100, timing runs)
The RGBA bytes are rebuilt from the normalized tensor (x * std + mean), so the letterbox padding has
the mean colour, as the fused models expect.

usage (from the project root):
    python scripts/make_inputs_res.py R
"""
import os
import sys, json, numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

R = int(sys.argv[1])
W = os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work"))   # output directory (outside the repo)
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:500]
tf = make_tf(R)
MEAN = np.array([123.675, 116.28, 103.53], np.float32).reshape(3, 1, 1)
STD = np.array([58.395, 57.12, 57.375], np.float32).reshape(3, 1, 1)
f = open(f"{W}/in400_{R}.f32", "wb")
u = open(f"{W}/in400_rgba_{R}.u8", "wb")
u1 = open(f"{W}/in100_rgba_{R}.u8", "wb")
for k, i in enumerate(ids):
    x = tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).float().numpy()
    x.tofile(f)
    # back to uint8 pixels, then HWC + alpha = 255 (Android ARGB_8888 byte order R, G, B, A)
    p = np.clip(np.round(x * STD + MEAN), 0, 255).astype(np.uint8)
    b = np.concatenate([p.transpose(1, 2, 0), np.full((R, R, 1), 255, np.uint8)], 2).tobytes()
    u.write(b)
    (u1.write(b) if k < 100 else None)
print("wrote", R)
