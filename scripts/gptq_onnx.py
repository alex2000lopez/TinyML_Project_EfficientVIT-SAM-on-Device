"""GPTQ weight quantization of the Conv layers of an fp32 encoder ONNX.

Why GPTQ is needed
------------------
With plain round-to-nearest int8 the 85 % encoder already has embedding error 0.56 (qsens.py).
About 10 convs are responsible: the 1x1 projection convs at the end of the MBConv blocks of
stages 3-4. Their own weight rounding error is normal (~0.9 %), but a few of their input channels
carry very large activations, and those channels amplify tiny weight errors.
GPTQ (Frantar et al. 2022) takes the inputs into account: it minimizes the *output* error
||W X - Q X||^2 instead of the weight error ||W - Q||^2. With it the all-int8 error drops from
0.56 to 0.015.

How it works (per conv)
-----------------------
1. We collect the conv's real inputs X on 32 calibration images (im2col for k x k convs) and
   build the Hessian H = X X^T of the layer-wise least-squares problem.
2. We quantize the weight matrix one input column at a time, in act-order (columns with the
   largest input energy diag(H) first).
3. After rounding a column, its error is spread over the columns that are not quantized yet,
   using the inverse Hessian (the Optimal Brain Surgeon update), so later columns compensate it.
Scales are symmetric per output channel. Depthwise convs have no cross-column term, so they are
simply rounded to nearest.

Inputs / outputs
----------------
    in.onnx   fp32 encoder (e.g. from export_npu_encoder.sh)
    out.onnx  the same fp32 graph, conv weights replaced by their dequantized int values
              (exactly on the integer grid), plus
    out.onnx.preq         names of the quantized weights
    out.onnx.scales.npz   per-channel scales (read by snap_qdq.py)
    out.onnx.bits.json    bit width of every weight (read by snap_qdq.py)

usage (from the project root):
    python scripts/gptq_onnx.py in.onnx out.onnx [ncal=32]
env: DAMP (0.01), CLIP (1 = per-row max scale; 'mse' = search the clip ratio per row),
     WBITS (8; bits for the non-depthwise convs), KEEP8 (comma list of convs kept at 8 bit),
     RES (512; input resolution), GT (1; torch threads)
"""
import sys, os, json

sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn.functional as F, onnx, onnxruntime as ort
from onnx import numpy_helper, helper, TensorProto
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"   # fixed COCO val2017 subset; ids[:N] calibrate, ids[100:] evaluate
COCO_IMAGES = "data/coco/val2017"

inp, outp = sys.argv[1:3]
NCAL = int(sys.argv[3]) if len(sys.argv) > 3 else 32
DAMP = float(os.environ.get("DAMP", 0.01))
CLIP = os.environ.get("CLIP", "1")
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[:NCAL]
tf = make_tf(int(os.environ.get("RES", 512)))  # env RES: input resolution
m = onnx.load(inp)
g = m.graph
W = {i.name: numpy_helper.to_array(i) for i in g.initializer}
# some exporters store weights as Constant nodes instead of initializers
cnode = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
W.update({k: numpy_helper.to_array(n.attribute[0].t) for k, n in cnode.items()})
convs = [n for n in g.node if n.op_type == "Conv" and n.input[1] in W]


def attr(n, k, d):
    return next((list(a.ints) if a.ints else a.i for a in n.attribute if a.name == k), d)


# ---------------------------------------------------------------------------
# Step 1: Hessians H = X X^T from real calibration inputs
# ---------------------------------------------------------------------------
# We expose the input tensor of every (non-depthwise) conv as an extra graph output, run the fp32
# model on the calibration images with ORT and accumulate X X^T per conv.
mm = onnx.ModelProto()
mm.CopyFrom(m)
need = sorted({n.input[0] for n in convs if attr(n, "group", 1) == 1} - {g.input[0].name})
for t in need:
    mm.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
s = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
names = [o.name for o in s.get_outputs()]
H, N = {}, {}
for j, i in enumerate(ids):
    x = tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).unsqueeze(0).float().numpy()
    ys = dict(zip(names, s.run(None, {g.input[0].name: x})))
    ys[g.input[0].name] = x
    for n in convs:
        if attr(n, "group", 1) != 1:
            continue
        w = W[n.input[1]]
        k = w.shape[2:]
        a = torch.from_numpy(ys[n.input[0]])
        if k == (1, 1) and attr(n, "strides", [1, 1]) == [1, 1]:
            X = a.flatten(2)[0]                      # (cin, pixels)
        else:
            # k x k conv: im2col, so every column of X is one receptive field (cin * k * k values)
            p = attr(n, "pads", [0, 0, 0, 0])
            X = F.unfold(a, k, padding=(p[0], p[1]), stride=tuple(attr(n, "strides", [1, 1])))[0]
        X = X.double()
        H[n.name] = H.get(n.name, 0) + X @ X.T
        N[n.name] = N.get(n.name, 0) + X.shape[1]
    print(f"calib {j + 1}/{NCAL}", flush=True) if (j + 1) % 8 == 0 else None

# ---------------------------------------------------------------------------
# Step 2: the quantization grid (symmetric, per output channel)
# ---------------------------------------------------------------------------
WBITS = int(os.environ.get("WBITS", 8))
KEEP8 = set(os.environ.get("KEEP8", "").split(",")) - {""}   # WBITS for group-1 convs; KEEP8 convs and depthwise stay 8-bit
QMAX, QMIN = 127, -128


def setbits(b):
    global QMAX, QMIN
    QMAX, QMIN = 2 ** (b - 1) - 1, -(2 ** (b - 1))


def scales(Wm, clip):
    """Per-row scale: max |w| * clip / QMAX, or (clip='mse') the clip ratio with the lowest weight MSE."""
    mx = Wm.abs().amax(1, keepdim=True).clamp_min(1e-12)
    if clip != "mse":
        return mx * float(clip) / QMAX
    best, bs = None, None
    for r in np.linspace(0.5, 1.0, 26):                       # per-row clip ratio minimizing weight MSE
        sc = mx * r / QMAX
        e = ((torch.clamp(torch.round(Wm / sc), QMIN, QMAX) * sc - Wm) ** 2).sum(1, keepdim=True)
        best = e if best is None else torch.minimum(best, e)
        bs = sc if bs is None else torch.where(e <= best, sc, bs)
    return bs


# ---------------------------------------------------------------------------
# Step 3: GPTQ for one weight matrix Wm (cout x cin*k*k) with Hessian Hm
# ---------------------------------------------------------------------------
def gptq(Wm, Hm):
    Wm = Wm.clone().double()
    d = Wm.shape[1]
    Hm = Hm.clone() / 1.0
    # input columns that never fire carry no information: zero them
    dead = torch.diag(Hm) == 0
    Hm[dead, dead] = 1
    Wm[:, dead] = 0
    # act-order: quantize the columns with the largest input energy first
    perm = torch.argsort(torch.diag(Hm), descending=True)
    Wm = Wm[:, perm]
    Hm = Hm[perm][:, perm]
    # damping keeps H invertible (DAMP x mean diagonal, as in the paper)
    Hm += DAMP * torch.mean(torch.diag(Hm)) * torch.eye(d, dtype=Hm.dtype)
    # upper Cholesky factor of H^-1: row i holds the update coefficients for column i
    Hn = Hm.numpy().copy()
    Hinv = np.linalg.inv(Hn)
    Hinv = (Hinv + Hinv.T) / 2
    Hi = torch.from_numpy(np.linalg.cholesky(Hinv).T.copy())   # numpy: torch cholesky_inverse corrupts memory on this Mac for large d
    sc = scales(Wm, CLIP)
    Q = torch.zeros_like(Wm)
    B = 128
    # lazy batch updates: inside a block of 128 columns we update column by column,
    # and the rest of the matrix gets the accumulated block error in one matmul
    for i1 in range(0, d, B):
        i2 = min(i1 + B, d)
        W1 = Wm[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hi1 = Hi[i1:i2, i1:i2]
        for i in range(i2 - i1):
            # round column i, then push its (scaled) error onto the remaining columns of the block
            w = W1[:, i:i + 1]
            q = torch.clamp(torch.round(w / sc), QMIN, QMAX) * sc
            Q1[:, i:i + 1] = q
            e = (w - q) / Hi1[i, i]
            W1[:, i:] -= e @ Hi1[i:i + 1, i:]
            E1[:, i:i + 1] = e
        Q[:, i1:i2] = Q1
        Wm[:, i2:] -= E1 @ Hi[i1:i2, i2:]
    global LAST_SC
    LAST_SC = sc
    # undo the act-order permutation
    return Q[:, torch.argsort(perm)]


# ---------------------------------------------------------------------------
# Step 4: quantize every conv
# ---------------------------------------------------------------------------
torch.set_num_threads(int(os.environ.get("GT", 1)))
new, done, SC, BITS = {}, [], {}, {}
for n in convs:
    w = torch.from_numpy(W[n.input[1]].astype(np.float64))
    Wm = w.reshape(w.shape[0], -1)
    b = WBITS if (n.name in H and n.name not in KEEP8) else 8
    setbits(b)
    BITS[n.input[1]] = b
    if n.name in H:
        how = "gptq"
        for k in range(4):   # numerical guard: more damping if the update blew up
            Q = gptq(Wm, H[n.name] / N[n.name]) if k == 0 else (lambda d: (globals().__setitem__("DAMP", d), gptq(Wm, H[n.name] / N[n.name]))[1])(DAMP * 10)
            if torch.isfinite(Q).all():
                break
            print(f"{n.name}: non-finite, retry with damp {DAMP * 10}", flush=True)
            how = f"gptq(damp retry {k + 1})"
        DAMP = float(os.environ.get("DAMP", 0.01))
        if not torch.isfinite(Q).all():
            sc = scales(Wm, CLIP)
            Q = torch.clamp(torch.round(Wm / sc), QMIN, QMAX) * sc
            how = "rtn (gptq failed)"
            LAST_SC = sc
    else:
        # depthwise conv (no Hessian): round to nearest
        sc = scales(Wm, CLIP)
        Q = torch.clamp(torch.round(Wm / sc), QMIN, QMAX) * sc
        how = "rtn"
        LAST_SC = sc
    Hm = H.get(n.name)
    if Hm is not None:   # output error proxy: tr((W-Q) H (W-Q)^T) / tr(W H W^T), vs plain rounding
        r = torch.clamp(torch.round(Wm / scales(Wm, "1")), QMIN, QMAX) * scales(Wm, "1")
        f = lambda D: float(torch.trace(D @ Hm @ D.T) / torch.trace(Wm @ Hm @ Wm.T)) ** 0.5
        print(f"{n.name:9s} {tuple(w.shape)} {how} w{b}: out err {f(Wm - Q):.4f} (rtn {f(Wm - r):.4f})", flush=True)
    assert torch.isfinite(Q).all()
    new[n.input[1]] = np.array(Q.reshape(w.shape).float().numpy(), dtype=np.float32, copy=True)
    assert np.isfinite(new[n.input[1]]).all()
    done.append(n.input[1])
    SC[n.input[1]] = LAST_SC.flatten().float().numpy().copy()
    # paranoia check from the cholesky_inverse memory corruption: every stored weight must stay finite
    bad = [k for k, v in new.items() if not np.isfinite(v).all()]
    print("CORRUPT after", n.name, bad, flush=True) if bad else None

# ---------------------------------------------------------------------------
# Step 5: write the quantized weights back into the fp32 graph
# ---------------------------------------------------------------------------
print("non-finite before write:", [k for k, v in new.items() if not np.isfinite(v).all()], flush=True)
for i in g.initializer:
    if i.name in new:
        i.CopyFrom(numpy_helper.from_array(new[i.name], i.name))
print("non-finite after write:", [i.name for i in g.initializer if numpy_helper.to_array(i).dtype.kind == "f" and not np.isfinite(numpy_helper.to_array(i)).all()], flush=True)
for k, n in cnode.items():
    if k in new:
        n.attribute[0].t.CopyFrom(numpy_helper.from_array(new[k], k))
onnx.save(m, outp)
open(outp + ".preq", "w").write(",".join(done))
np.savez(outp + ".scales.npz", **{k: v for k, v in SC.items()})
json.dump(BITS, open(outp + ".bits.json", "w"))
print("saved", outp, len(done), "convs")
