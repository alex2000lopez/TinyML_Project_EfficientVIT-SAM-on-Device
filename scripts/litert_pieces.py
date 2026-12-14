"""Export the (LiteRT-patched) encoder as pieces for mixed-precision GPU execution:
A: image -> stage2 out (128x64x64) ; B: stage2 -> stage3 out (256x32x32) ; C: stage3 -> stage4 out (512x16x16) ; D: (s2, s3, s4) -> neck output before LayerNorm2d (256x64x64)
usage (tinyml_litert env): litert_pieces.py R outdir [ckpt.pt] [--cfg json]; ckpt = state dict of a distilled/pruned patched encoder (optional)

Role in the final pipeline: lat_probes.sh uses it (`--enc probe.pt --center-all --bicubic --full-only`) to export each
latency probe as one LiteRT GPU model (FULL.tflite) for the phone timings that drive latency-aware pruning.
The --center calibration images are read from $TINYML_WORK/imgs/img_000..015.f32 (16 normalized 512 px COCO
images); without them, similar COCO images are used."""
import sys, json, os
sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import torch, warnings
warnings.filterwarnings("ignore")
import litert_torch
import litertpatch
from qlib import load_model, fold_batchnorm
R, outdir = int(sys.argv[1]), sys.argv[2]
os.makedirs(outdir, exist_ok=True)
m = load_model(torch.device("cpu"))
fold_batchnorm(m)
if "--enc" in sys.argv:        # pruned+retrained encoder saved by retrain_policy.py ({"encoder": BN-folded module, "policy": ...}); same graph patches apply afterwards
    m.image_encoder = torch.load(sys.argv[sys.argv.index("--enc") + 1], map_location="cpu", weights_only=False)["encoder"].float().eval()
ck = None
if len(sys.argv) > 3 and sys.argv[3].endswith(".pt"):
    import modlib
    ck = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
    m = modlib.load_folded("cpu")
    modlib.drop_blocks(m, ck["cfg"].get("drop", []))
    if ck.get("plan"):
        modlib.apply_plan(m, ck["plan"])
    m.image_encoder.load_state_dict(ck["image_encoder"])
litertpatch.enable(m, bicubic_mm="--bicubic" in sys.argv)
if "--center" in sys.argv or "--center-all" in sys.argv:
    import numpy as np
    X = torch.from_numpy(np.stack([np.fromfile(os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "imgs", f"img_{i:03d}.f32"), np.float32).reshape(3, 512, 512) for i in range(16)]))
    if R != 512:
        X = torch.nn.functional.interpolate(X, size=(R, R), mode='bilinear', align_corners=False)
    with torch.no_grad():
        ref0 = m.image_encoder(X[:1])
    print("centered convs:", litertpatch.center_convs(m, X, stages=(1, 2, 3, 4), kinds=(litertpatch.MBConv, litertpatch.FusedMBConv), neck=True) if "--center-all" in sys.argv else litertpatch.center_convs(m, X))
    with torch.no_grad():
        print("centering changes the fp32 output by", float((m.image_encoder(X[:1]) - ref0).norm() / ref0.norm()))
enc = m.image_encoder.eval()
st = enc.backbone.stages
class A(torch.nn.Module):
    def forward(self, x):
        for i in range(3):
            x = st[i](x)
        return x
class B(torch.nn.Module):
    def forward(self, x):
        return st[3](x)
class C(torch.nn.Module):
    def forward(self, x):
        return st[4](x)
class D(torch.nn.Module):
    def forward(self, s2, s3, s4):
        fd = enc.neck({"stage2": s2, "stage3": s3, "stage4": s4})
        return fd["sam_encoder"]
class FULL(torch.nn.Module):
    def forward(self, x):
        fd = enc.neck(enc.backbone(x))
        return fd["sam_encoder"]  # neck output before LayerNorm2d (applied on the CPU)
# fixed-resolution shapes derived from a real forward
x = torch.randn(1, 3, R, R)
with torch.no_grad():
    s2 = A()(x)
    s3 = B()(s2)
    s4 = C()(s3)
    ref = D()(s2, s3, s4)
    full = enc.norm(ref)
print("shapes", tuple(s2.shape), tuple(s3.shape), tuple(s4.shape), tuple(ref.shape))
for name, mod, args in ((("FULL", FULL(), (x,)),) if "--full-only" in sys.argv else (("FULL", FULL(), (x,)), ("A", A(), (x,)), ("B", B(), (s2,)), ("C", C(), (s3,)), ("D", D(), (s2, s3, s4)))):
    litert_torch.convert(mod.eval(), args).export(os.path.join(outdir, f"{name}.tflite"))
    print("exported", name)
