"""Operator fusion: move the app's CPU pre- and post-processing into the encoder graph.

Why
---
Without fusion the app has to do, on the CPU and for every frame: normalize the bitmap into a
float tensor ((p - mean) / std), copy 3 MB of floats into ORT, let ORT quantize the graph input to
uint16 and dequantize the output (QNN does not accept Q/DQ nodes on graph inputs/outputs), and run
the final LayerNorm2d (~5 ms). With these steps inside the NPU graph the app just hands over the
bitmap's bytes and reads back the final embedding. On the phone the model call gets 1.3 ms slower
(9.5 vs 8.2 ms) but the app's encoder stage drops from 18.2 to 14.9 ms.

What is added (14 nodes, kept fp16 on the HTP by listing them in out.onnx.fused_nodes.txt)
------------------------------------------------------------------------------------------
  front: uint8 RGBA pixels [1,512,512,4] (Android ARGB_8888 bitmap bytes) -> float -> drop alpha
         -> NHWC to NCHW -> (p - mean) / std -> the old input
  back : final LayerNorm2d over the 256 channels (eps 1e-6, the checkpoint's own affine) on the old
         output -> 'embedding' [1,256,64,64] float32
The letterbox padding must be filled with the mean colour, so that it normalizes to ~0, like the
zero padding of the float pipeline.

Note on the uint8 -> float step: we use DequantizeLinear(scale 1, zero point 0) instead of Cast.
QNN's HTP Cast from uint8 to float is broken: it returns 0/1 like a bool cast (255 -> 1). The first
fused model with Cast gave COCO box 61 / clicks 5; with DequantizeLinear it matches the Mac.

usage (from the project root; applied to the fp32 GPTQ model before quantization):
    python scripts/fuse_io.py in.onnx ckpt.pt out.onnx
writes out.onnx.fused_nodes.txt (node names to keep out of quantization)
env: RES (512; input resolution)
"""
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, onnx, torch, modlib  # noqa
from onnx import helper, numpy_helper, TensorProto

inp, ck, outp = sys.argv[1:4]
m = onnx.load(inp)
g = m.graph
X = g.input[0].name
Y = g.output[0].name

# ---------------------------------------------------------------------------
# Step 1: the final LayerNorm2d parameters of this checkpoint
# ---------------------------------------------------------------------------
_c = torch.load(ck, weights_only=False)
if "ln" in _c:   # QAT checkpoints (distill_prompt.py with ONNX_STUDENT / QDQ_STUDENT) keep only the retrained LayerNorm's state dict
    lw = _c["ln"]["weight"].float().cpu().numpy().reshape(1, -1, 1, 1)
    lb = _c["ln"]["bias"].float().cpu().numpy().reshape(1, -1, 1, 1)
    eps = 1e-6
else:
    ln = [x for x in _c["encoder"].modules() if type(x).__name__ == "LayerNorm2d"][-1]
    lw = ln.weight.detach().float().numpy().reshape(1, -1, 1, 1)
    lb = ln.bias.detach().float().numpy().reshape(1, -1, 1, 1)
    eps = float(getattr(ln, "eps", 1e-6))

# ---------------------------------------------------------------------------
# Step 2: constants (ImageNet mean / std in pixel units, slice indices, LayerNorm affine)
# ---------------------------------------------------------------------------
MEAN = np.array([123.675, 116.28, 103.53], np.float32).reshape(1, 3, 1, 1)
STD = np.array([58.395, 57.12, 57.375], np.float32).reshape(1, 3, 1, 1)
C = lambda n, a: g.initializer.append(numpy_helper.from_array(np.asarray(a), n))
C("fz_mean", MEAN)
C("fz_istd", (1.0 / STD).astype(np.float32))
C("fz_s0", np.array([0], np.int64))
C("fz_s3", np.array([3], np.int64))
C("fz_ax3", np.array([3], np.int64))
C("fz_ax1", np.array([1], np.int64))
C("fz_eps", np.array(eps, np.float32))
C("fz_lw", lw)
C("fz_lb", lb)
# uint8 -> float via DequantizeLinear(scale 1, zero point 0): QNN's HTP Cast from uint8 is wrong (255 -> 1, like a bool cast)
C("fz_one", np.array(1.0, np.float32))
C("fz_zp", np.array(0, np.uint8))

# ---------------------------------------------------------------------------
# Step 3: the front (pixels -> normalized NCHW) and back (LayerNorm2d) nodes
# ---------------------------------------------------------------------------
front = [helper.make_node("DequantizeLinear", ["pixels", "fz_one", "fz_zp"], ["fz_f"], name="fz_cast"),
         helper.make_node("Slice", ["fz_f", "fz_s0", "fz_s3", "fz_ax3"], ["fz_rgb"], name="fz_slice"),
         helper.make_node("Transpose", ["fz_rgb"], ["fz_chw"], name="fz_nchw", perm=[0, 3, 1, 2]),
         helper.make_node("Sub", ["fz_chw", "fz_mean"], ["fz_c"], name="fz_sub"),
         helper.make_node("Mul", ["fz_c", "fz_istd"], [X], name="fz_norm")]
# LayerNorm2d written out: (y - mean_c) / sqrt(var_c + eps) * w + b, statistics over the channel axis
back = [helper.make_node("ReduceMean", [Y, "fz_ax1"], ["fz_mu"], name="ln_mean", keepdims=1),
        helper.make_node("Sub", [Y, "fz_mu"], ["fz_d"], name="ln_sub"),
        helper.make_node("Mul", ["fz_d", "fz_d"], ["fz_d2"], name="ln_sq"),
        helper.make_node("ReduceMean", ["fz_d2", "fz_ax1"], ["fz_var"], name="ln_var", keepdims=1),
        helper.make_node("Add", ["fz_var", "fz_eps"], ["fz_ve"], name="ln_eps"),
        helper.make_node("Sqrt", ["fz_ve"], ["fz_sd"], name="ln_sqrt"),
        helper.make_node("Div", ["fz_d", "fz_sd"], ["fz_n"], name="ln_div"),
        helper.make_node("Mul", ["fz_n", "fz_lw"], ["fz_nw"], name="ln_w"),
        helper.make_node("Add", ["fz_nw", "fz_lb"], ["embedding"], name="ln_b")]

# ---------------------------------------------------------------------------
# Step 4: splice them in and replace the graph input / output
# ---------------------------------------------------------------------------
nodes = list(g.node)
del g.node[:]
g.node.extend(front + nodes + back)
del g.input[:]
g.input.append(helper.make_tensor_value_info("pixels", TensorProto.UINT8, [1, int(__import__("os").environ.get("RES", 512)), int(__import__("os").environ.get("RES", 512)), 4]))
del g.output[:]
g.output.append(helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 256, 64, 64]))
onnx.checker.check_model(m)
onnx.save(m, outp)
open(outp + ".fused_nodes.txt", "w").write(",".join(n.name for n in front + back))
print("saved", outp)
