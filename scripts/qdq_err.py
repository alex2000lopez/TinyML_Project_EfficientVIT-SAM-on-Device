"""Embedding error of a QDQ (or any) encoder ONNX vs its fp32 reference ONNX (Mac ORT CPU).

Both outputs go through the final LayerNorm2d taken from a torch checkpoint, then we report the
relative L2 error sqrt(sum (a - b)^2 / sum a^2) over n held-out images (ids[100:100+n]) and the mean
cosine similarity. This is the "error" column of the quantization tables (e.g. 0.015 for int8 GPTQ).

usage (from the project root):
    python scripts/qdq_err.py ref.onnx test.onnx ckpt.pt [n=8]
"""
import sys, json

sys.path.insert(0, "scripts")
import numpy as np, torch, onnxruntime as ort
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

ref, tst, ck = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
ln = [x for x in torch.load(ck, weights_only=False)["encoder"].modules() if type(x).__name__ == "LayerNorm2d"][-1]
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:100 + n]
tf = make_tf(512)
so = ort.SessionOptions()
a = ort.InferenceSession(ref, so, providers=["CPUExecutionProvider"])
b = ort.InferenceSession(tst, so, providers=["CPUExecutionProvider"])
num = den = 0.0
cs = []
for i in ids:
    x = tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).unsqueeze(0).float().numpy()
    with torch.no_grad():
        ya = ln(torch.from_numpy(a.run(None, {"input_image": x})[0])).numpy()
        yb = ln(torch.from_numpy(b.run(None, {"input_image": x})[0])).numpy()
    num += ((ya - yb) ** 2).sum()
    den += (ya ** 2).sum()
    cs.append(float((ya * yb).sum() / np.sqrt((ya ** 2).sum() * (yb ** 2).sum())))
print(f"{tst}: rel L2 err after LN {np.sqrt(num / den):.4f}  cosine {np.mean(cs):.4f}")
