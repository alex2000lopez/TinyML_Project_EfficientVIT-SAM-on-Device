"""Put our own weight grid (GPTQ or QAT) into a QDQ model made by ORT's quantizer.

What it does
------------
ORT's static quantizer (`quantize_qnn_centered.py`) always picks its own per-channel weight
scales from the min/max of each weight. Our weights, however, were already rounded onto a
specific integer grid by GPTQ (`gptq_onnx.py`) or learned by QAT (`distill_prompt.py WQ=4`).
If we let ORT re-pick the scales, the phone would run slightly different weights than the ones
we evaluated. So for every per-channel weight DequantizeLinear we rewrite:
  - the integer tensor (int8, or int4 packed two values per byte),
  - the per-channel scale,
  - the zero point (always 0, symmetric),
so that DQ(int) == our weights exactly.
Weights that have no known scale (not in SRC) are re-rounded to int8, symmetric per channel.

Then we requantize every conv/Gemm/ConvTranspose bias (see the Step 3 comment for why this is
needed on the Qualcomm NPU).

Inputs / outputs
----------------
    qdq.onnx  : QDQ model from quantize_qnn_centered.py
    grid.onnx : the fp32 model that was quantized (its conv weights are already on our grid)
    SRC       : GPTQ  <x>.scales.npz (and <x>.bits.json next to it, written by gptq_onnx.py)
                or a QAT checkpoint .pt with "wq" / "wq_scales" (matched to grid.onnx by value)
    out.onnx  : the QDQ model with our grid and requantized biases

usage (from the project root):
    python scripts/snap_qdq.py qdq.onnx grid.onnx SRC out.onnx [--decoder]

Encoder vs decoder behaviour
----------------------------
The default is the recipe the shipped encoder assets were built with. `--decoder` (passed by
qdq_dec.py) switches off the two encoder-only steps, which would change the decoder graphs:
  - per-tensor 4-D constants are also snapped to int8 (the encoder has one, `/Constant_81_output_0`,
    [1, 32, 1, 256]; the decoder's `dense` input constant is 4-D too and must stay on ORT's uint16 grid);
  - the opset is always raised to 21 (the decoder stays at its opset 17, with com.microsoft Q/DQ).
"""
import sys, os, json

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, onnx
from onnx import numpy_helper, helper, TensorProto

qp, gp, src, outp = sys.argv[1:5]
# --decoder: keep the decoder behaviour (see the docstring); without it we rebuild the encoder assets exactly
DEC = "--decoder" in sys.argv[5:]

# ---------------------------------------------------------------------------
# Step 1: collect our grid (weights, per-channel scales and bit widths)
# ---------------------------------------------------------------------------
# G: name -> fp32 weight of the grid model; S: name -> per-channel scale; B: name -> bits (4 or 8)
G = {i.name: numpy_helper.to_array(i) for i in onnx.load(gp).graph.initializer}
S, B = {}, {}
if src.endswith(".npz"):
    # GPTQ: scales were saved by gptq_onnx.py, bit widths beside them (all 8-bit if missing)
    S = dict(np.load(src))
    bj = src.replace(".scales.npz", ".bits.json")
    B = json.load(open(bj)) if os.path.exists(bj) else {k: 8 for k in S}
else:
    # QAT checkpoint: the scales are stored per torch module name, so we find the ONNX initializer
    # with exactly the same values to know which ONNX weight each module corresponds to
    import torch, modlib  # noqa

    ck = torch.load(src, weights_only=False)
    enc = ck["encoder"]
    wq = ck["wq"]
    for name, s in ck["wq_scales"].items():
        w = dict(enc.named_modules())[name].weight.detach().numpy()
        k = next(k for k, v in G.items() if v.shape == w.shape and np.abs(v - w).max() == 0)
        S[k] = s
        B[k] = ck.get("wq_bits", {}).get(name, wq)

m = onnx.load(qp)
g = m.graph
I = {i.name: i for i in g.initializer}


def put(name, arr, dt):
    """Write (or overwrite) an initializer. int4 has no numpy dtype, so we pack it by hand."""
    if dt == TensorProto.INT4:
        # pack two int4 per byte (low nibble first), as raw_data
        v = arr.flatten().astype(np.int16) & 0xF
        v = np.concatenate([v, np.zeros(len(v) % 2, np.int16)])
        t = helper.make_tensor(name, dt, arr.shape, (v[0::2] | (v[1::2] << 4)).astype(np.uint8).tobytes(), raw=True)
    else:
        t = numpy_helper.from_array(arr, name)
    if name in I:
        I[name].CopyFrom(t)
    else:
        g.initializer.append(t)


# ---------------------------------------------------------------------------
# Step 2: rewrite every per-channel weight DequantizeLinear onto our grid
# ---------------------------------------------------------------------------
# For weight w with scale s we store q = clip(round(w / s)); since w is already on the grid,
# q * s reproduces w exactly (maxdev reports how far off we are, it should be ~0).
nsnap = {4: 0, 8: 0}
maxdev = 0.0
for n in g.node:
    if n.op_type != "DequantizeLinear" or not n.input[0].endswith("_quantized"):
        continue
    base = n.input[0][:-len("_quantized")]
    if base not in G or G[base].ndim not in (2, 4) or len(n.input) < 2:
        continue
    # per-tensor DQ (scalar / 1-element scale): ORT left it on its uint16 grid. For the encoder the shipped
    # assets have the one 4-D constant of this kind on an int8 grid (scale shape (1,), no axis attribute),
    # so we do the same: one row = the whole tensor. Per-tensor 2-D weights, and everything in the decoder,
    # stay as ORT wrote them (the decoder's 4-D `dense` constant must keep its uint16 grid).
    per_tensor = I[n.input[1]].dims in ([], [1])
    if per_tensor and (DEC or G[base].ndim != 4):
        continue
    # channel axis: 0 for Conv / Gemm(transB=1), 1 for ConvTranspose / Gemm(transB=0)
    ax = 0 if per_tensor else next((a.i for a in n.attribute if a.name == "axis"), 1)
    ax = ax % G[base].ndim
    w = np.moveaxis(G[base].astype(np.float32), ax, 0)
    f = w.reshape(w.shape[0], -1)
    b = B.get(base, 8)
    # our scale if we have one, otherwise plain symmetric int8 (max |w| / 127)
    s = S[base].astype(np.float32) if base in S else np.maximum(np.abs(f).max(1), 1e-12) / 127
    qx = 2 ** (b - 1) - 1
    q = np.clip(np.round(f / s[:, None]), -qx - 1, qx).astype(np.int8)
    maxdev = max(maxdev, float(np.abs(q * s[:, None] - f).max() / (np.abs(f).max() + 1e-12))) if base in S else maxdev
    dt = TensorProto.INT4 if b == 4 else TensorProto.INT8
    put(n.input[0], np.moveaxis(q.reshape(w.shape), 0, ax), dt)
    put(n.input[1], s, TensorProto.FLOAT)
    zp = np.zeros(len(s), np.int8)
    put(n.input[2], zp, dt) if len(n.input) > 2 else None
    for a in n.attribute:
        if a.name == "axis":
            a.i = ax
    nsnap[b] += 1

# ---------------------------------------------------------------------------
# Step 3: requantize the biases to act_scale x weight_scale
# ---------------------------------------------------------------------------
# A quantized conv computes sum(q_x * q_w) in int32 and the result has scale act_scale * weight_scale.
# The bias is added to that int32 accumulator, so it must be stored as int32 with exactly the same
# scale: bias_scale = act_scale * weight_scale (per output channel). ORT wrote the biases with its
# own weight scales, which we just changed in Step 2.
# If we skip this, QNN does not recognise DQ(x), DQ(w), DQ(b) -> Conv as one quantized conv: it
# rejects the per-channel DQs as standalone ops, and with int4 weights the HTP graph compiler ran
# out of memory (bad_alloc). int8 happened to tolerate the small mismatch, int4 did not.
P = {o: x for x in g.node for o in x.output}   # tensor name -> producer node
nb = 0
arr = lambda nm: numpy_helper.to_array(I[nm]) if I[nm].data_type != TensorProto.INT4 else None
for c in g.node:
    if c.op_type not in ("Conv", "Gemm", "ConvTranspose") or len(c.input) < 3:
        continue
    da, dw, db = P.get(c.input[0]), P.get(c.input[1]), P.get(c.input[2])
    if not (da and dw and db) or any(d.op_type != "DequantizeLinear" for d in (da, dw, db)) or db.input[0] not in I:
        continue
    sa = float(numpy_helper.to_array(I[da.input[1]]))
    sw = numpy_helper.to_array(I[dw.input[1]]).astype(np.float64)
    bq = numpy_helper.to_array(I[db.input[0]]).astype(np.float64)
    bs = numpy_helper.to_array(I[db.input[1]]).astype(np.float64)
    # float bias = old int32 * old scale; new int32 = round(float bias / (act_scale * new weight scale))
    b = bq * bs
    s = sa * sw
    q = np.clip(np.round(b / s), -2 ** 31, 2 ** 31 - 1).astype(np.int32)
    put(db.input[0], q, TensorProto.INT32)
    put(db.input[1], s.astype(np.float32), TensorProto.FLOAT)
    if len(db.input) > 2:
        put(db.input[2], np.zeros_like(q), TensorProto.INT32)
    nb += 1
print("requantized", nb, "conv biases to act_scale * weight_scale")

# ---------------------------------------------------------------------------
# Step 4: save (opset 21 for the encoder: int4 tensors and standard-domain uint16 Q/DQ need it)
# ---------------------------------------------------------------------------
# Encoder: always raise to 21, also for int8-only models. qdq_std_domain.py leaves a graph with an older
# opset unchanged, so without this the shipped int8 encoders (standard-domain Q/DQ, opset 21) cannot be
# rebuilt. Decoder (--decoder): only when int4 is present, so int8 decoders keep their opset 17.
if (nsnap[4] or not DEC) and m.opset_import[0].version < 21:
    for o in m.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 21
onnx.save(m, outp)
print(f"snapped {nsnap} weight DQs; max grid deviation of our weights {maxdev:.2e} (0 = exactly on grid) -> {outp}")
