"""Run an encoder ONNX on the Mac (ORT CPU) over N preprocessed inputs, like our phone benchmark tool does.

Input: one raw float32 file with N x 3x512x512 normalized images (make_phone_inputs.py).
Output: N embeddings as one raw float32 file (before the final LayerNorm for unfused models; apply
apply_ln_batch.py, then eval_phone_emb.py, to get COCO scores). This is how the "Mac" COCO numbers of
the QDQ models were computed.

usage (from the project root):
    python scripts/run_onnx_batch.py model.onnx in.f32 out.f32 N
"""
import sys, numpy as np, onnxruntime as ort

mp, src, dst, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
s = ort.InferenceSession(mp, providers=["CPUExecutionProvider"])
x = np.memmap(src, np.float32, "r", shape=(N, 3, 512, 512))
with open(dst, "wb") as f:
    for i in range(N):
        f.write(s.run(None, {s.get_inputs()[0].name: x[i:i + 1].copy()})[0].astype(np.float32).tobytes())
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
