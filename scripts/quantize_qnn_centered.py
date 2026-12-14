"""ORT static quantization (QDQ) of the NPU encoder graph for the Qualcomm HTP (ONNX Runtime QNN).

What it does
------------
We use ORT's QNN quantization helpers to insert QuantizeLinear / DequantizeLinear pairs:
  - activations: uint16 by default (A16). The HTP runs 16-bit activations natively, and this
    encoder needs them: with 8-bit activations the masks collapse even after QAT.
  - weights: per output channel (int8 for the shipped models, `--wt i8`).
  - calibration: MinMax ranges on COCO ids[:N] (outside the 400-image evaluation set ids[100:500]).
Mixed precision is done by keeping nodes in float with --excl_nodes. For the shipped models these
are the LiteMLA attention core (attn_core_nodes.txt: the 20 MatMul / Slice / denominator Add
nodes, whose range is up to +-2000 so the denominator would round to 0 and the Div blow up, plus
the 4 Div nodes) and, for fused models, the pre/post-processing nodes added by fuse_io.py. The HTP then runs
those nodes in fp16.

The weights chosen here are later replaced by our exact GPTQ/QAT grid (snap_qdq.py).

usage (tinyml_evit env, from the project root):
    python scripts/quantize_qnn_centered.py in.onnx out.onnx [--act u16|u8] [--wt u8|i8|i4] [--n 32]
        [--types Conv,...] [--excl_from NODE --excl_to NODE] [--excl_nodes a,b,...] [--rgba] [--a16 t1,t2,...]
  --rgba : the model is fused (fuse_io.py) and takes uint8 RGBA pixels instead of a normalized tensor
  --a16  : activation tensors kept at 16 bit when --act u8 (mixed A8/A16)
env: RES (512; input resolution)
"""
import sys, json, argparse, numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize, CalibrationMethod
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--act", default="u16")
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--wt", default="u8")
ap.add_argument("--types", default="")
ap.add_argument("--excl_from", default="")
ap.add_argument("--excl_to", default="")
ap.add_argument("--excl_nodes", default="")
ap.add_argument("--rgba", action="store_true")
ap.add_argument("--a16", default="")
a = ap.parse_args()
import os
SCR = os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "scratch")   # unused scratch directory
import torch
import litertpatch  # noqa
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[:a.n]

RES = int(os.environ.get("RES", 512))
tf = make_tf(RES)  # env RES: input resolution


# ---------------------------------------------------------------------------
# Step 1: calibration data
# ---------------------------------------------------------------------------
class R(CalibrationDataReader):
    """Feeds the calibration images, either normalized (input_image) or as uint8 RGBA (pixels)."""

    def __init__(self):
        self.it = iter(ids)

    def get_next(self):
        i = next(self.it, None)
        if i is None:
            return None
        x = tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).unsqueeze(0).float().numpy()
        if not a.rgba:
            return {"input_image": x}
        # undo the normalization and add alpha = 255
        p = np.clip(np.round(x[0] * STDP + MEANP), 0, 255).astype(np.uint8)          # fused models (fuse_io.py) take uint8 RGBA pixels
        return {"pixels": np.concatenate([p.transpose(1, 2, 0), np.full((RES, RES, 1), 255, np.uint8)], 2)[None]}


# ImageNet mean / std in pixel units (what the SAM transform uses)
MEANP = np.array([123.675, 116.28, 103.53], np.float32).reshape(3, 1, 1)
STDP = np.array([58.395, 57.12, 57.375], np.float32).reshape(3, 1, 1)
T = {"u8": QuantType.QUInt8, "u16": QuantType.QUInt16, "i8": QuantType.QInt8, "i4": QuantType.QInt4}

# ---------------------------------------------------------------------------
# Step 2: QNN pre-processing (op fusions ORT wants before quantizing for QNN)
# ---------------------------------------------------------------------------
src = a.inp
try:
    pre = a.inp.replace(".onnx", "_qpre.onnx")
    changed = qnn_preprocess_model(a.inp, pre)
    src = pre if changed else a.inp
except Exception as e:
    print("preprocess skipped:", e)

# ---------------------------------------------------------------------------
# Step 3: nodes kept in float (mixed precision)
# ---------------------------------------------------------------------------
import onnx as _ox

_names = [n.name for n in _ox.load(src).graph.node]


def _idx(nm):
    return _names.index(nm)


excl = None
if a.excl_from:
    lo = _idx(a.excl_from)
    hi = _idx(a.excl_to) if a.excl_to else len(_names)
    excl = _names[lo:hi + 1]   # --excl_from/--excl_to node names: keep this node range in float
if a.excl_nodes:
    excl = (excl or []) + [x for x in a.excl_nodes.split(",") if x in _names]
    print("excluded", len(excl), "nodes")

# ---------------------------------------------------------------------------
# Step 4: quantize
# ---------------------------------------------------------------------------
cfg = get_qnn_qdq_config(src, R(), activation_type=T[a.act], weight_type=T[a.wt], per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                         op_types_to_quantize=a.types.split(",") if a.types else None, nodes_to_exclude=excl,
                         init_overrides={t: [{"quant_type": QuantType.QUInt16}] for t in a.a16.split(",") if t} if a.a16 else None)   # --a16: these activation tensors stay 16-bit (mixed A8/A16)
quantize(src, a.out, cfg)
print("saved", a.out)
