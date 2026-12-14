"""Choose which convs can use 4-bit weights (int4/int8 mixed precision).

Inputs are two GPTQ outputs of the same fp32 model (gptq_onnx.py with WBITS=8 and WBITS=4).
1. Sensitivity: we measure the embedding error when ONE conv uses its 4-bit weights and all the
   others stay 8-bit.
2. Greedy order: we sort the convs by (error increase / number of parameters), i.e. the convs that
   save the most bytes for the least error come first, and switch them to 4 bits cumulatively.
   Every 4 convs we measure the error again, which gives the size-vs-error curve
   (outputs/quant/mixed85.json, mixed70.json).
Activations are fp32 here; the chosen mix is re-checked as a real A16 QDQ model afterwards.
make_mixed.py then builds the model with the first K convs of `order` at 4 bits.

Error = relative L2 of the embedding after the final LayerNorm2d vs the fp32 model, on NEV
held-out COCO images (ids[100:100+NEV]).

usage (from the project root):
    python scripts/mixed_w4.py fp32.onnx g8.onnx g4.onnx ckpt.pt out.json
env: NEV (8)
"""
import sys, os, json

sys.path.insert(0, "scripts")
import numpy as np, torch, onnx, onnxruntime as ort
from onnx import numpy_helper
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

fp, g8p, g4p, ck, outp = sys.argv[1:6]
NEV = int(os.environ.get("NEV", 8))

# ---------------------------------------------------------------------------
# Step 1: evaluation images and the fp32 reference embeddings
# ---------------------------------------------------------------------------
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:100 + NEV]
tf = make_tf(512)
EV = [tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).unsqueeze(0).float().numpy() for i in ids]
# the ONNX graph ends before the final LayerNorm2d, so we apply the checkpoint's own LayerNorm in torch
ln = [x for x in torch.load(ck, weights_only=False)["encoder"].modules() if type(x).__name__ == "LayerNorm2d"][-1]
post = lambda y: ln(torch.from_numpy(y)).detach().numpy()


def winit(m):
    return {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}


m8 = onnx.load(g8p)
W8 = winit(m8)
W4 = winit(onnx.load(g4p))
bits = json.load(open(g4p + ".bits.json"))
cand = [k for k, b in bits.items() if b == 4]          # group-1 convs GPTQ'd at 4 bits
conv = {n.input[1]: n.name for n in m8.graph.node if n.op_type == "Conv"}
P = {k: W8[k].size for k in bits}   # parameters per weight
tot = sum(P.values())


def run(m, x):
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"input_image": x})


rs = ort.InferenceSession(fp, providers=["CPUExecutionProvider"])
ref = [post(rs.run(None, {"input_image": x})[0]) for x in EV]


def err(s4):
    """Embedding error of the 8-bit model with the weights in s4 replaced by their 4-bit version."""
    m = onnx.ModelProto()
    m.CopyFrom(m8)
    for i in m.graph.initializer:
        if i.name in s4:
            i.CopyFrom(numpy_helper.from_array(W4[i.name], i.name))
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    num = den = 0.0
    for x, r in zip(EV, ref):
        y = post(s.run(None, {"input_image": x})[0])
        num += ((y - r) ** 2).sum()
        den += (r ** 2).sum()
    return float(np.sqrt(num / den))


mb = lambda s4: sum(P[k] * (0.5 if k in s4 else 1) for k in P) / 1e6           # weight MB (int8 = 1 byte, int4 = 0.5)

# ---------------------------------------------------------------------------
# Step 2: sensitivity of each conv alone at 4 bits
# ---------------------------------------------------------------------------
e8 = err(set())
print(f"all 8-bit: err {e8:.4f}, {mb(set()):.2f} MB; all candidates 4-bit: err {err(set(cand)):.4f}, {mb(set(cand)):.2f} MB", flush=True)
sens = {}
for k in cand:
    sens[k] = err({k}) - e8
    print(f"  {conv[k]:9s} {W8[k].shape} params {P[k] / 1e6:.3f}M  d_err {sens[k]:+.4f}", flush=True)

# ---------------------------------------------------------------------------
# Step 3: greedy order by error per parameter -> size vs error curve
# ---------------------------------------------------------------------------
order = sorted(cand, key=lambda k: sens[k] / P[k])
curve = []
s4 = set()
for j, k in enumerate(order):
    s4.add(k)
    if j % 4 == 3 or j == len(order) - 1:
        e = err(s4)
        curve.append({"n4": len(s4), "mb": mb(s4), "err": e, "last": conv[k]})
        print(f"greedy {len(s4):2d} convs 4-bit: {mb(s4):.2f} MB err {e:.4f}", flush=True)
json.dump({"e8": e8, "sens": {conv[k]: v for k, v in sens.items()}, "order": [k for k in order], "curve": curve, "total_mb8": mb(set())}, open(outp, "w"), indent=1)
