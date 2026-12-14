"""Per-layer quantization sensitivity of an fp32 encoder ONNX (fake quantization, Mac ORT CPU).

Why
---
The first int8 attempts on the NPU failed (embedding error 0.5-0.9) and ORT's QDQ model does not
tell us *which* tensors are responsible. Here we simulate the quantization inside the fp32 graph,
one tensor or one conv at a time, to find them. This is how we found the two causes:
  - weights: ~10 projection convs of stages 3-4 (fixed with GPTQ, gptq_onnx.py),
  - activations: the 20 LiteMLA attention-core tensors (kept fp16 on the NPU).

How
---
1. Calibrate once: MinMax range of every float tensor on COCO ids[:NCAL] (ranges include 0, like ORT).
2. For any set of activation tensors we insert the fake-quant chain
       x -> (clip(round(x/s) + zp, 0, qmax) - zp) * s      (asymmetric uint, like ORT QDQ MinMax)
   and we fake-quantize Conv weights per output channel (symmetric).
3. Error = relative L2 after the final LayerNorm2d vs fp32 on held-out images ids[100:100+NEV]
   (same metric as qdq_err.py).

usage (from the project root):
    python scripts/qsens.py model.onnx ckpt.pt out.jsonl MODE [abits=16] [wbits=8]
  MODE all      : everything quantized / weights only / activations only (sanity check vs ORT QDQ)
  MODE single   : one tensor (activation) or one conv (weights) quantized at a time, rest fp32
  MODE loo      : everything quantized except one tensor / one conv (leave-one-out)
  MODE excl:a,b : everything quantized except the listed tensor / weight names
env: NCAL (32), NEV (4), A16 (activations kept 16-bit when abits=8), PREQ (weights already on the
     int grid), REF (fp32 reference model), EXCL_ACT (activations kept float), TAG, ACTS_ONLY
"""
import sys, os, json, time

sys.path.insert(0, "scripts")
import numpy as np, torch, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto
from modlib import make_tf, read_rgb
from pycocotools.coco import COCO

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"

mp, ck, outp, mode = sys.argv[1:5]
AB = int(sys.argv[5]) if len(sys.argv) > 5 else 16
WB = int(sys.argv[6]) if len(sys.argv) > 6 else 8
NCAL, NEV = int(os.environ.get("NCAL", 32)), int(os.environ.get("NEV", 4))
coco = COCO(COCO_ANNOTATIONS)
allids = json.load(open(SUBSET_IDS))
tf = make_tf(512)
img = lambda i: tf(read_rgb(f"{COCO_IMAGES}/{coco.imgs[i]['file_name']}")).unsqueeze(0).float().numpy()
ln = [x for x in torch.load(ck, weights_only=False)["encoder"].modules() if type(x).__name__ == "LayerNorm2d"][-1]


def post(y):
    with torch.no_grad():
        return ln(torch.from_numpy(y)).numpy()


# ---------------------------------------------------------------------------
# Step 1: read the graph (weights, conv weights, activation tensors)
# ---------------------------------------------------------------------------
base = onnx.load(mp)
g = base.graph
# Constant nodes -> initializers (weights are Constant nodes in this export)
consts = {}
for n in list(g.node):
    if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
        consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
inits.update(consts)
nodes = [n for n in g.node if n.op_type != "Constant"]
INP = g.input[0].name
OUT = g.output[0].name
convw = [n.input[1] for n in nodes if n.op_type == "Conv" and n.input[1] in inits]
# float activation tensors: graph input + outputs of nodes that produce float (skip Greater -> bool)
acts = [INP] + [n.output[0] for n in nodes if n.op_type not in ("Greater",)]
producer = {n.output[0]: n for n in nodes}
producer[INP] = None
print(f"{len(nodes)} nodes, {len(convw)} conv weights, {len(acts)} activation tensors", flush=True)


# ---------------------------------------------------------------------------
# Step 2: build a fake-quantized copy of the graph
# ---------------------------------------------------------------------------
def build(qacts, qw, extra_out=()):
    """fp32 model with fake-quant on activation tensors qacts (dict name -> (scale, zp)) and quantized conv weights qw (set)."""
    m = onnx.ModelProto()
    m.CopyFrom(base)
    gg = m.graph
    keep = [n for n in gg.node if n.op_type != "Constant"]
    del gg.node[:]
    newinit = []
    for k, v in inits.items():
        if k in qw:
            v = fq_weight(v, k)
        newinit.append(numpy_helper.from_array(v.astype(v.dtype), k))
    del gg.initializer[:]
    gg.initializer.extend(newinit)
    # for every quantized tensor t we add Div -> Round -> Add(zp) -> Clip -> Sub(zp) -> Mul, output t_fq,
    # and every consumer of t reads t_fq instead
    ren = {}
    pre = []
    for t, (s, zp) in qacts.items():
        q = 2 ** abits(t) - 1
        o = t + "_fq"
        cs = [numpy_helper.from_array(np.array(s, np.float32), o + "_s"), numpy_helper.from_array(np.array(zp, np.float32), o + "_z"),
              numpy_helper.from_array(np.array(0, np.float32), o + "_lo"), numpy_helper.from_array(np.array(q, np.float32), o + "_hi")]
        gg.initializer.extend(cs)
        pre.append((t, [helper.make_node("Div", [t, o + "_s"], [o + "_a"]), helper.make_node("Round", [o + "_a"], [o + "_b"]),
                        helper.make_node("Add", [o + "_b", o + "_z"], [o + "_c"]), helper.make_node("Clip", [o + "_c", o + "_lo", o + "_hi"], [o + "_d"]),
                        helper.make_node("Sub", [o + "_d", o + "_z"], [o + "_e"]), helper.make_node("Mul", [o + "_e", o + "_s"], [o])]))
        ren[t] = o
    # rebuild the node list in topological order: each fake-quant chain right after its producer
    out_nodes = [x for t, ns in pre if t == INP for x in ns]
    for n in keep:
        for i, nm in enumerate(n.input):
            if nm in ren:
                n.input[i] = ren[nm]
        out_nodes.append(n)
        for t, ns in pre:
            if t == n.output[0]:
                out_nodes.extend(ns)
    gg.node.extend(out_nodes)
    if OUT in ren:
        o = gg.output[0]
        o.name = ren[OUT]
    for e in extra_out:
        gg.output.append(helper.make_tensor_value_info(e, TensorProto.FLOAT, None))
    return m


A16 = set(os.environ.get("A16", "").split(",")) - {""}   # mixed precision: these activations use 16 bits when AB=8


def abits(t):
    return 16 if t in A16 else AB


PREQ = set(os.environ.get("PREQ", "").split(",")) - {""}   # weight names already on the int grid (e.g. GPTQ output): leave as is


def fq_weight(w, name=None):
    """Symmetric per-output-channel fake quantization of a conv weight (round to nearest)."""
    w = w.astype(np.float32)
    f = w.reshape(w.shape[0], -1)
    if WB >= 16 or name in PREQ:
        return w
    qmax = 2 ** (WB - 1) - 1
    s = np.abs(f).max(1, keepdims=True) / qmax
    s[s == 0] = 1
    return (np.clip(np.round(f / s), -qmax - 1, qmax) * s).reshape(w.shape).astype(np.float32)


def sess(m):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------
# Step 3: calibration (MinMax over NCAL images; ranges include 0 like ORT), cached in out.jsonl.calibN.npz
# ---------------------------------------------------------------------------
calf = outp + f".calib{NCAL}.npz"
if os.path.exists(calf):
    z = np.load(calf)
    rng = {k: (float(z[k][0]), float(z[k][1])) for k in z.files}
else:
    s = sess(build({}, set(), extra_out=[a for a in acts if a not in (INP, OUT)]))
    names = [o.name for o in s.get_outputs()]
    rng = {}
    for i in allids[:NCAL]:
        x = img(i)
        ys = dict(zip(names, s.run(None, {INP: x})))
        ys[INP] = x
        for k, v in ys.items():
            lo, hi = float(min(v.min(), 0)), float(max(v.max(), 0))
            a, b = rng.get(k, (lo, hi))
            rng[k] = (min(a, lo), max(b, hi))
    np.savez(calf, **{k: np.array(v) for k, v in rng.items()})
    print("calibrated", len(rng), flush=True)


def qp(t):
    """Asymmetric (scale, zero point) of tensor t: s = (max - min) / (2^bits - 1), zp = round(-min / s)."""
    lo, hi = rng[t]
    s = max(hi - lo, 1e-12) / (2 ** abits(t) - 1)
    return (s, float(np.round(-lo / s)))


# ---------------------------------------------------------------------------
# Step 4: error of a quantization choice vs the fp32 reference
# ---------------------------------------------------------------------------
EV = [img(i) for i in allids[100:100 + NEV]]
_rs = sess(onnx.load(os.environ["REF"])) if os.environ.get("REF") else sess(build({}, set()))   # REF: original fp32 model when mp holds pre-quantized weights
ref = [post(_rs.run(None, {INP: x})[0]) for x in EV]


def err(qa, qw):
    s = sess(build({t: qp(t) for t in qa}, set(qw)))
    num = den = 0.0
    for x, r in zip(EV, ref):
        y = post(s.run(None, {INP: x})[0])
        num += ((y - r) ** 2).sum()
        den += (r ** 2).sum()
    return float(np.sqrt(num / den))


f = open(outp, "a")


def log(**k):
    k.update(model=os.path.basename(mp), abits=AB, wbits=WB, nev=NEV)
    f.write(json.dumps(k) + "\n")
    f.flush()
    print(json.dumps(k), flush=True)


def desc(t):
    n = producer.get(t)
    return n.op_type if n is not None else "input"


wname = {n.input[1]: n.name for n in nodes if n.op_type == "Conv"}

# ---------------------------------------------------------------------------
# Step 5: the experiment selected by MODE
# ---------------------------------------------------------------------------
XA = set(os.environ.get("EXCL_ACT", "").split(",")) - {""}   # activation tensors kept float (mixed precision)
if XA:
    acts = [a for a in acts if a not in XA]
if mode == "all":
    tag = os.environ.get("TAG", "")
    log(kind="all", tag=tag, err=err(acts, convw))
    log(kind="weights_only", tag=tag, err=err([], convw))
    log(kind="acts_only", tag=tag, err=err(acts, []))
    # the 15 widest activation ranges (where the attention-core outliers show up)
    hi = sorted(rng.items(), key=lambda kv: kv[1][1] - kv[1][0], reverse=True)[:15]
    for k, (lo, h) in hi:
        print(f"range {k} ({desc(k)}): [{lo:.3g}, {h:.3g}]")
elif mode == "single":
    for t in acts:
        log(kind="act", t=t, op=desc(t), lo=rng[t][0], hi=rng[t][1], err=err([t], []))
    if not os.environ.get("ACTS_ONLY"):
        for w in convw:
            log(kind="w", t=wname[w], err=err([], [w]))
elif mode == "loo":
    for t in acts:
        log(kind="act_loo", t=t, op=desc(t), err=err([a for a in acts if a != t], convw))
    for w in convw:
        log(kind="w_loo", t=wname[w], err=err(acts, [x for x in convw if x != w]))
elif mode.startswith("excl:"):
    ex = set(mode[5:].split(","))
    wx = {w for w in convw if wname[w] in ex}
    log(kind="excl", excl=sorted(ex), err=err([a for a in acts if a not in ex], [w for w in convw if w not in wx]))
