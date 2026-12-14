"""Apply a checkpoint's own final LayerNorm2d to N pre-norm embeddings (N x 256x64x64 float32).

The unfused NPU graphs stop before the final LayerNorm2d (the app applies it on the CPU). Each
distilled / QAT model has its own retrained LayerNorm, so we take it from the matching checkpoint
(using the original model's LayerNorm cost 1.2-1.4 % embedding error).

usage (from the project root):
    python scripts/apply_ln_batch.py ckpt.pt in.f32 out.f32 N
"""
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import torch, numpy as np
import modlib  # noqa: makes efficientvit importable for unpickling

ck, src, dst, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
# the last LayerNorm2d of the encoder is the final one (after the neck)
ln = [x for x in torch.load(ck, weights_only=False)["encoder"].modules() if type(x).__name__ == "LayerNorm2d"][-1]
x = np.memmap(src, np.float32, "r").reshape(N, 256, 64, 64)
with open(dst, "wb") as out, torch.no_grad():
    for i in range(0, N, 20):
        out.write(ln(torch.from_numpy(np.array(x[i:i + 20]))).numpy().astype(np.float32).tobytes())
print("wrote", dst)
