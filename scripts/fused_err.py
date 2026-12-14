"""Embedding error of a fused encoder (uint8 RGBA in, LayerNorm out; fuse_io.py) vs the unfused fp32 pipeline.

The reference is the fp32 unfused ONNX on the normalized input followed by the checkpoint's
LayerNorm2d in torch. Inputs are the first N held-out images of the prepared input files
(in400.f32 and in400_rgba.u8, from make_phone_inputs.py / make_inputs_res.py).

usage (from the project root):
    python scripts/fused_err.py fused.onnx ref_fp32.onnx ln_ckpt.pt [N=8]
env: RES (512; uses in400_<RES>.f32 / in400_rgba_<RES>.u8 when RES != 512)
"""
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, onnxruntime as ort, torch, modlib  # noqa

# Where the prepared input tensors live (outside the repo)
import os
WORK_DIR = os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work"))

f, r, ck = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 8

R = int(os.environ.get("RES", 512))
sfx = "" if R == 512 else f"_{R}"   # env RES: inputs in400{sfx}.f32 / in400_rgba{sfx}.u8
u = np.memmap(f"{WORK_DIR}/in400_rgba{sfx}.u8", np.uint8, "r", shape=(400, R, R, 4))
x = np.memmap(f"{WORK_DIR}/in400{sfx}.f32", np.float32, "r", shape=(400, 3, R, R))
a = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
b = ort.InferenceSession(r, providers=["CPUExecutionProvider"])
ln = [q for q in torch.load(ck, weights_only=False)["encoder"].modules() if type(q).__name__ == "LayerNorm2d"][-1]
num = den = 0.0
for i in range(N):
    ya = a.run(None, {"pixels": u[i:i + 1].copy()})[0]
    with torch.no_grad():
        yb = ln(torch.from_numpy(b.run(None, {"input_image": x[i:i + 1].copy()})[0])).numpy()
    num += ((ya - yb) ** 2).sum()
    den += (yb ** 2).sum()
print(f"{f.split('/')[-1]}: rel err vs fp32 {np.sqrt(num / den):.4f}")
