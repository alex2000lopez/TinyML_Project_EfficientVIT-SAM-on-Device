"""Class-style (Lab 4) post-training quantization for the L0 encoder, in simulated ("pseudo") quantization.

Methods follow the Lab 4 notebook:
  * linear quantization: q = clamp(round(x / scale) + zero_point, qmin, qmax)  (linear_quantize)
  * activations: per-tensor, asymmetric, scale = (max - min) / (qmax - qmin)    (get_quantization_scale_and_zero_point),
    but with STATIC min/max (or percentile) ranges from a calibration set instead of per-batch ranges
  * weights: per-output-channel, symmetric, zero_point = 0, scale = max|w| / qmax (linear_quantize_weight_per_channel)
  * AWQ-style scaling: s = mean|x|^alpha with a grid search over alpha (auto_scale_block), applied as
    conv(x / s, W * s) with an explicit per-input-channel multiply (GELU is not positively homogeneous, so s cannot be folded away)
  * Lab 2 style per-layer sensitivity scan to choose layers kept in floating point (mixed precision)
Rounding uses a straight-through estimator so the same layers can be used for quantization-aware fine-tuning.

Role in the final pipeline
--------------------------
Most of this file is the early (Lab 4 style) simulated-quantization study, which was superseded by
GPTQ + ORT QDQ (gptq_onnx.py, quantize_qnn_centered.py, snap_qdq.py). The final pipeline only uses
  * load_model(): the pretrained EfficientViT-SAM L0 (checkpoint under efficientvit/assets),
  * fold_batchnorm(): BatchNorm folded into the convs, as in the deployed graph.
The rest is kept because many exploratory scripts import it.

Library module (no command line); run scripts from the project root so the relative paths work.
"""
import sys, json, copy

sys.path.insert(0, "efficientvit")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2

# Paths (relative to the project root). Underscore names, so `from qlib import *` does not export them.
_L0_CHECKPOINT = "efficientvit/assets/checkpoints/efficientvit_sam/efficientvit_sam_l0.pt"   # from Hugging Face (see CODE_GUIDE.md)
_COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
_COCO_IMAGES = "data/coco/val2017"

# ---------------------------------------------------------------------------
# Lab 4 primitives: linear quantization r = S (q - Z)
# ---------------------------------------------------------------------------
def get_quantized_range(bitwidth):
    return -(1 << (bitwidth - 1)), (1 << (bitwidth - 1)) - 1

def round_ste(x):
    return x + (torch.round(x) - x).detach()

def linear_quantize(x, bitwidth, scale, zero_point):
    qmin, qmax = get_quantized_range(bitwidth)
    return torch.clamp(round_ste(x / scale) + zero_point, qmin, qmax)

def scale_zero_point(fp_min, fp_max, bitwidth):
    qmin, qmax = get_quantized_range(bitwidth)
    scale = max((fp_max - fp_min) / (qmax - qmin), 1e-12)
    # Z = round(q_min - r_min / S), clipped to the integer range
    zp = int(round(qmin - fp_min / scale))
    zp = max(qmin, min(qmax, zp))
    return scale, zp

def quantize_weight_per_channel(w, bitwidth):
    """returns the dequantized (pseudo-quantized) weight and the per-channel scales (zero_point = 0)"""
    _, qmax = get_quantized_range(bitwidth)
    scale = (w.abs().flatten(1).amax(1) / qmax).clamp(min=1e-12).view(-1, *([1] * (w.dim() - 1)))
    return linear_quantize(w, bitwidth, scale, 0) * scale, scale.flatten()

def sign_ste(x):
    return x + (torch.sign(x) - x).detach()

def quantize_weight(w, bits, group=0, clip_search=False):
    """General weight (pseudo-)quantizer. group=0: per-output-channel; group=g: groups of g consecutive input elements per output channel
    (Lab 4 AWQ uses g=128). bits>=2: symmetric uniform on [-qmax, qmax] (zero_point 0, Lab 4 formula), optional MSE-optimal clipping search;
    bits==1: binary (XNOR-Net style): sign(w) * mean|w| per row/group (straight-through estimator). Returns dequantized weight."""
    shp = w.shape
    o = shp[0]
    flat = w.reshape(o, -1)
    if group and flat.shape[1] % group == 0 and flat.shape[1] > group:
        flat = flat.reshape(-1, group)
    if bits == 1:
        q = sign_ste(flat) * flat.abs().mean(dim=1, keepdim=True).detach()
    else:
        qmax = (1 << (bits - 1)) - 1
        amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        if clip_search:
            best_scale, best_err = None, None
            for r in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
                sc = (amax * r / qmax).detach()
                err = (flat - linear_quantize(flat.detach(), bits, sc, 0) * sc).pow(2).sum(dim=1, keepdim=True)
                if best_err is None:
                    best_scale, best_err = sc, err
                else:
                    better = err < best_err
                    best_scale = torch.where(better, sc, best_scale)
                    best_err = torch.where(better, err, best_err)
            scale = best_scale
        else:
            scale = (amax / qmax).detach()
        q = linear_quantize(flat, bits, scale, 0) * scale
    return q.reshape(shp)

# ---------------------------------------------------------------------------
# Simulated quantized conv
# ---------------------------------------------------------------------------
class QConv(nn.Module):
    """Wraps an nn.Conv2d. modes: 'fp' (float), 'calib' (float, record input ranges), 'quant' (simulated W/A quantization)."""
    def __init__(self, conv, name):
        super().__init__()
        self.conv, self.name = conv, name
        self.mode, self.w_bits, self.a_bits = "fp", 8, 8
        self.register_buffer("s", None)            # AWQ per-input-channel scale (None = off)
        self.xmin, self.xmax = float("inf"), float("-inf")
        self.samples = []                           # for percentile calibration
        self.pct = None
        self.a_scale, self.a_zp = None, 0
        self.keep_float = False
        self.w_group, self.w_clip = 0, False
        self.act_quant = True                       # False = weight-only quantization (activations stay float)
        self.wq = None
        self.export_mode = False                    # use torch.fake_quantize_* so torch.onnx.export emits QuantizeLinear/DequantizeLinear
        self.qat = False                            # recompute the quantized weight every forward (STE) for fine-tuning

    @property
    def depthwise(self):
        return self.conv.groups > 1

    def prepare_weight(self):
        w = self.conv.weight.data.float()
        if self.s is not None:
            w = w * self.s.view(1, -1, 1, 1)
        self.wq = quantize_weight(w, self.w_bits, self.w_group, self.w_clip)

    def finalize_calibration(self):
        if self.pct is not None and self.samples:
            v = torch.cat(self.samples)
            lo, hi = torch.quantile(v, 1 - self.pct).item(), torch.quantile(v, self.pct).item()
            self.xmin, self.xmax = min(lo, 0.0), max(hi, 0.0)
        self.xmin, self.xmax = min(self.xmin, 0.0), max(self.xmax, 0.0)   # range must contain 0
        self.a_scale, self.a_zp = scale_zero_point(self.xmin, self.xmax, self.a_bits)
        self.samples = []

    def forward(self, x):
        if self.s is not None:
            x = x / self.s.view(1, -1, 1, 1)
        if self.mode == "calib":
            self.xmin = min(self.xmin, x.min().item())
            self.xmax = max(self.xmax, x.max().item())
            if self.pct is not None:
                f = x.flatten()
                idx = torch.randint(0, f.numel(), (min(200000, f.numel()),), device=f.device)
                self.samples.append(f[idx].float().cpu())
        if self.mode == "quant" and not self.keep_float and self.export_mode:
            c = self.conv
            # activation: the class int8 grid [-128, 127] with zero point zp equals uint8 [0, 255] with zero point zp + 128 (identical values)
            x = torch.fake_quantize_per_tensor_affine(x, float(self.a_scale), int(self.a_zp) + 128, 0, 255)
            w = c.weight if self.s is None else c.weight * self.s.view(1, -1, 1, 1)
            _, sc = quantize_weight_per_channel(w.detach(), self.w_bits)
            wq = torch.fake_quantize_per_channel_affine(w, sc.float(), torch.zeros(sc.numel(), dtype=torch.int32), 0, -128, 127)
            return F.conv2d(x, wq, c.bias, c.stride, c.padding, c.dilation, c.groups)
        if self.mode == "quant" and not self.keep_float:
            if self.act_quant:
                x = (linear_quantize(x, self.a_bits, self.a_scale, self.a_zp) - self.a_zp) * self.a_scale
            c = self.conv
            wq = self.wq
            if self.qat:
                w = c.weight if self.s is None else c.weight * self.s.view(1, -1, 1, 1)
                wq = quantize_weight(w, self.w_bits, self.w_group, self.w_clip)
            return F.conv2d(x, wq, c.bias, c.stride, c.padding, c.dilation, c.groups)
        if self.s is not None:   # float path with scaling folded into the weights
            c = self.conv
            return F.conv2d(x, c.weight * self.s.view(1, -1, 1, 1), c.bias, c.stride, c.padding, c.dilation, c.groups)
        return self.conv(x)

# ---------------------------------------------------------------------------
# Model utilities (load_model and fold_batchnorm are used by the final pipeline)
# ---------------------------------------------------------------------------
def load_model(device):
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    m = create_efficientvit_sam_model("efficientvit-sam-l0", pretrained=True,
        weight_url=_L0_CHECKPOINT).eval()
    return m.to(device)

@torch.no_grad()
def fold_batchnorm(model):
    """Fold BatchNorm2d into the preceding conv (what the exported ONNX graph already has)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    from efficientvit.models.nn.ops import ConvLayer
    n = 0
    for mod in model.image_encoder.modules():
        if isinstance(mod, ConvLayer) and isinstance(mod.norm, nn.BatchNorm2d):
            mod.conv = fuse_conv_bn_eval(mod.conv, mod.norm)
            mod.norm = None
            n += 1
    return n

def wrap_convs(model):
    """Replace every nn.Conv2d of the image encoder by a QConv; returns {name: QConv}."""
    q = {}
    def rec(parent, prefix):
        for cname, child in list(parent.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, nn.Conv2d):
                qc = QConv(child, full)
                setattr(parent, cname, qc)
                q[full] = qc
            else:
                rec(child, full)
    rec(model.image_encoder, "")
    return q

def load_images(model, ids, device):
    from pycocotools.coco import COCO
    coco = COCO(_COCO_ANNOTATIONS)
    xs = []
    for i in ids:
        img = cv2.cvtColor(cv2.imread(f"{_COCO_IMAGES}/{coco.imgs[i]['file_name']}"), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            xs.append(model.transform(img).unsqueeze(0).float())
    return torch.cat(xs).to(device)

@torch.no_grad()
def embeddings(model, X, bs=4):
    return torch.cat([model.image_encoder(X[i:i + bs]) for i in range(0, len(X), bs)])

def rel_err(a, b):
    return ((a - b).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1)).mean().item()

def set_mode(q, mode, **kw):
    for c in q.values():
        c.mode = mode
        for k, v in kw.items():
            setattr(c, k, v)

@torch.no_grad()
def calibrate(model, q, Xcal, pct=None, bs=4):
    set_mode(q, "calib")
    for c in q.values():
        c.pct = pct
        c.xmin, c.xmax, c.samples = float("inf"), float("-inf"), []
    embeddings(model, Xcal, bs)
    for c in q.values():
        c.finalize_calibration()

@torch.no_grad()
def enable_quant(q, w_bits=8, a_bits=8, keep_float=(), group=0, clip=False):
    for n, c in q.items():
        c.w_bits, c.a_bits, c.w_group, c.w_clip = w_bits, a_bits, group, clip
    # activation ranges depend on a_bits: recompute scale/zp from stored min/max
    for n, c in q.items():
        c.a_scale, c.a_zp = scale_zero_point(c.xmin, c.xmax, a_bits)
        c.prepare_weight()
        c.keep_float = n in keep_float
        c.mode = "quant"

# ---------------------------------------------------------------------------
# AWQ-style scaling (Lab 4 auto_scale_block, per conv)
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_inputs(model, q, Xs):
    """store inputs of every non-depthwise QConv for a few images"""
    store = {n: [] for n, c in q.items() if not c.depthwise}
    hooks = [c.register_forward_pre_hook(lambda m, i, n=n: store[n].append(i[0].detach().cpu())) for n, c in q.items() if not c.depthwise]
    set_mode(q, "fp")
    embeddings(model, Xs, 1)
    for h in hooks:
        h.remove()
    return {n: torch.cat(v) for n, v in store.items()}

@torch.no_grad()
def awq_search(q, inputs, w_bits=8, a_bits=8, n_grid=20, min_k=0):
    """per layer, grid-search alpha in [0, 1): s = mean|x|^alpha (normalised), minimise the output MSE of the
    quantized conv (weights AND activations quantized) against the float conv."""
    report = {}
    for n, c in q.items():
        if n not in inputs:
            continue
        conv = c.conv
        x = inputs[n].float().to(conv.weight.device)
        if conv.weight[0].numel() < min_k:
            continue
        ref = F.conv2d(x, conv.weight.float(), conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
        s_x = x.abs().mean(dim=(0, 2, 3)).clamp(min=1e-5)
        best = (float("inf"), 0.0, None)
        for g in range(n_grid):
            alpha = g / n_grid
            s = s_x.pow(alpha)
            s = (s / (s.max() * s.min()).sqrt()).clamp(min=1e-4)
            xs = x / s.view(1, -1, 1, 1)
            sc, zp = scale_zero_point(min(xs.min().item(), 0.0), max(xs.max().item(), 0.0), a_bits)
            xq = (linear_quantize(xs, a_bits, sc, zp) - zp) * sc
            wq = quantize_weight_per_channel(conv.weight.float() * s.view(1, -1, 1, 1), w_bits)[0]
            out = F.conv2d(xq, wq, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
            err = (out - ref).pow(2).mean().item()
            if err < best[0]:
                best = (err, alpha, s.clone())
        report[n] = (best[1], best[0])
        c.s = best[2]
    return report

# ---------------------------------------------------------------------------
# Lab 2 style sensitivity scan
# ---------------------------------------------------------------------------
@torch.no_grad()
def sensitivity_scan(model, q, Xs, ref, w_bits=8, a_bits=8):
    """quantize ONE conv at a time (others float) and measure the embedding error"""
    res = {}
    for n, c in q.items():
        for o in q.values():
            o.keep_float = True
        c.w_bits, c.a_bits = w_bits, a_bits
        c.a_scale, c.a_zp = scale_zero_point(c.xmin, c.xmax, a_bits)
        c.prepare_weight()
        c.keep_float = False
        for o in q.values():
            o.mode = "quant"
        res[n] = rel_err(ref, embeddings(model, Xs))
        c.keep_float = True
    return res

# ---------------------------------------------------------------------------
# Rebuild a saved QAT / PTQ model
# ---------------------------------------------------------------------------
def build_from_checkpoint(path, device, act_quant=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = load_model(device)
    fold_batchnorm(model)
    if ck["args"].get("init"):
        model.image_encoder = torch.load(ck["args"]["init"], weights_only=False)["encoder"].to(device).eval()
    q = wrap_convs(model)
    for n, c in q.items():
        c.conv.load_state_dict(ck["state"][n])
        c.conv.to(device)
        if n in ck["s"]:
            c.s = ck["s"][n].to(device)
        c.xmin, c.xmax = ck["act"][n]
    a = ck["args"]
    enable_quant(q, a["wbits"], a["abits"], keep_float=set(ck["keep"]), group=a.get("group", 0), clip=a.get("clip", False))
    for n in ck.get("mix8", []):
        q[n].w_bits, q[n].w_group, q[n].w_clip = 8, 0, False
        q[n].prepare_weight()
    for n in ck.get("low", []):
        q[n].w_bits = a.get("lowbits", 3)
        q[n].prepare_weight()
    for c in q.values():
        c.act_quant = act_quant
    return model, q
