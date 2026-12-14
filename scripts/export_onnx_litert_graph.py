"""Export the encoder as the static, NPU-friendly ONNX graph (opset 20) that the phone runs.

What the graph contains
-----------------------
The image encoder up to the neck output, *before* the final LayerNorm2d (the app, or fuse_io.py,
applies that LayerNorm). The litertpatch.py rewrites are applied:
  - LiteMLA attention with the ones-row denominator (no pad / gather / broadcast),
  - exact bicubic upsampling as two 1x1 convs,
  - BatchNorm folded into the convs,
  - optionally mean-centered point convs (default on; the NPU recipe passes --nocenter),
  - optionally the GELU tail mask (--tail=-4 on the post-depthwise GELUs of stages 3-4).
The NPU recipe is in export_npu_encoder.sh, which also runs onnxsim on the result.

usage (tinyml_evit env, from the project root):
    python scripts/export_onnx_litert_graph.py out.onnx [--enc ckpt.pt] [--nocenter]
        [--tail=-4 --tail_in=backbone.stages.3,backbone.stages.4 --tail_contains=depth_conv]
        [--explicit_gelu] [--sigmoid_gelu] [--gelu_explicit_in=prefixes] [--runtime_mu] [--probes] [--ckpt full.pt]
  --enc   : pruned / retrained encoder ({"encoder": module}) instead of the original L0
  --probes: also output the 5 stage outputs (for bisecting NPU errors)
env: RES (512; export at another input resolution, the embedding stays 64x64)
"""
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, torch
import litertpatch
from qlib import load_model, fold_batchnorm
from efficientvit.models.nn.ops import MBConv, FusedMBConv

# Paths (relative to the project root unless absolute)
import os
SCR = os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "scratch")   # scratch directory for exported graphs
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"
EXAMPLE_INPUT = "outputs/phone/input.f32"   # one preprocessed image (1x3x512x512), used as the tracing input

# ---------------------------------------------------------------------------
# Step 1: load the model (original L0, or a pruned encoder) with BatchNorm folded
# ---------------------------------------------------------------------------
m = load_model(torch.device("cpu"))
fold_batchnorm(m)
if "--enc" in sys.argv:        # pruned+retrained encoder ({"encoder": BN-folded module}) from retrain_policy.py / retrain_res.py; same graph patches apply
    m.image_encoder = torch.load(sys.argv[sys.argv.index("--enc") + 1], map_location="cpu", weights_only=False)["encoder"].float().eval()
litertpatch.enable(m, bicubic_mm=True)

# ---------------------------------------------------------------------------
# Step 2: calibration images for the mean-centering (16 images)
# ---------------------------------------------------------------------------

if os.path.exists(f"{SCR}/imgs/img_000.f32"):
    X = torch.from_numpy(np.stack([np.fromfile(f"{SCR}/imgs/img_{i:03d}.f32", np.float32).reshape(3, 512, 512) for i in range(16)]))
else:                          # no saved images: the same kind of calibration input (16 COCO training-core images, normalized 512 px)
    from modlib import make_tf, read_rgb
    import json as _j
    from pycocotools.coco import COCO as _C

    _c = _C(COCO_ANNOTATIONS)
    _ids = _j.load(open(SUBSET_IDS))[:16]
    _tf = make_tf(512)
    X = torch.stack([_tf(read_rgb(f"{COCO_IMAGES}/{_c.imgs[i]['file_name']}")).float() for i in _ids])

# ---------------------------------------------------------------------------
# Step 3: graph rewrites selected on the command line
# ---------------------------------------------------------------------------
holder = litertpatch.MuHolder()
mu_all = None
if "--explicit_gelu" in sys.argv:
    litertpatch.explicit_gelu(m)
if "--sigmoid_gelu" in sys.argv:
    litertpatch.sigmoid_gelu(m)
# GELU tail mask (the shipped NPU fix): --tail=THR, restricted by --tail_in=prefixes and --tail_contains=substring
for a_ in sys.argv:
    if a_.startswith("--tail="):
        litertpatch.tail_clamp_gelu(m, float(a_.split("=", 1)[1]), prefixes=tuple(next((b.split("=", 1)[1].split(",") for b in sys.argv if b.startswith("--tail_in=")), [])) or None, contains=next((b.split("=", 1)[1] for b in sys.argv if b.startswith("--tail_contains=")), None))
if "--ckpt" in sys.argv:
    m.image_encoder.load_state_dict(torch.load(sys.argv[sys.argv.index("--ckpt") + 1], map_location="cpu", weights_only=False)["image_encoder"])
for a_ in sys.argv:
    if a_.startswith("--gelu_explicit_in="):
        litertpatch.explicit_gelu(m, prefixes=tuple(a_.split("=", 1)[1].split(",")))
if "--runtime_mu" in sys.argv:
    mu_all = litertpatch.center_convs_runtime(m, X, holder)
    mu_all.numpy().astype(np.float32).tofile(sys.argv[1] + ".mu.f32")
    print("runtime mean vector:", tuple(mu_all.shape))
elif "--nocenter" not in sys.argv:
    with torch.no_grad():
        litertpatch.center_convs(m, X, stages=(1, 2, 3, 4), kinds=(MBConv, FusedMBConv), neck=True)
m.requires_grad_(False)
enc = m.image_encoder.eval()


# ---------------------------------------------------------------------------
# Step 4: the exported module (backbone stages -> neck, no final LayerNorm)
# ---------------------------------------------------------------------------
class FULL(torch.nn.Module):
    def forward(self, input_image, mu_all=None):
        if mu_all is not None:
            holder.mu_all = mu_all
        outs = []
        a = input_image
        for st in enc.backbone.stages:
            a = st(a)
            outs.append(a)
        pn = enc.neck({"stage2": outs[2], "stage3": outs[3], "stage4": outs[4]})["sam_encoder"]
        return (pn, *outs) if "--probes" in sys.argv else pn


# ---------------------------------------------------------------------------
# Step 5: trace and export
# ---------------------------------------------------------------------------
x = torch.from_numpy(np.fromfile(EXAMPLE_INPUT, np.float32).reshape(1, 3, 512, 512))
RES = int(os.environ.get("RES", 512))           # env RES: export at another input resolution (embedding stays 64x64)
if RES != 512:
    x = torch.nn.functional.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False)
args = (x, mu_all) if mu_all is not None else (x,)
with torch.no_grad():
    torch.onnx.export(FULL().eval(), args, sys.argv[1], input_names=["input_image", "mu_all"] if mu_all is not None else ["input_image"], output_names=["pn", "s0", "s1", "s2", "s3", "s4"] if "--probes" in sys.argv else ["pn"], opset_version=20, dynamo=False)
print("exported", sys.argv[1])
