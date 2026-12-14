"""Graph rewrites of the EfficientViT-SAM encoder for mobile backends (LiteRT GPU and the Qualcomm NPU).

Importing this module monkey-patches the forward methods of a few efficientvit / torch modules.
Every rewrite is switched on per module instance (flags such as `_litert`, `_tail`), so a frozen
original teacher and a patched student can live in the same process.

Sections
--------
1. LiteRT-friendly ops (enable):
   - UpSampleLayer: bicubic resize -> either exact bicubic as two 1x1 convs (bicubic_mm=True,
     what the NPU graph uses) or bilinear. Bicubic is not a TFLite builtin and decomposes into
     GATHER_ND, which the GPU delegate does not run.
   - LiteMLA: ReLU linear attention with a row of ones concatenated to v, so the denominator
     comes out of the same matmul (no pad / gather / broadcast and no separate sum).
2. Mean-centering of the 1x1 reductions (center_convs): conv(x - mu) with bias + W mu. Same
   function, but the fp16 partial sums no longer carry the large positive post-GELU mean
   (this fixed the LiteRT GPU fp16 model; on the NPU it turned out not to matter).
3. fp16 storage simulation (enable_fp16_sim), for NPU-aware fine-tuning experiments.
4. Centering with a runtime mean vector (center_convs_runtime), a diagnostic for the NPU.
5. GELU variants (explicit_gelu, sigmoid_gelu, tail_clamp_gelu). The shipped NPU models use
   tail_clamp_gelu: the HTP's native Gelu is inaccurate in the far negative tail, and the large
   cancelling 1x1 reductions of stages 3-4 amplify that error (embedding error 0.56). Since the
   true GELU is below 1.3e-4 in magnitude for x < -4, we multiply the output by (x > -4) on the
   10 post-depthwise GELUs of stages 3 and 4. That brings the error to 0.04 at 10.8 ms
   (an explicit tanh-GELU everywhere also works, but costs 64 ms).

Used as a library by export_onnx_litert_graph.py, quantize_qnn_centered.py and others.
"""
import sys

sys.path.insert(0, "efficientvit")
import torch, torch.nn.functional as F
from efficientvit.models.nn.ops import LiteMLA, UpSampleLayer

# ---------------------------------------------------------------------------
# 1. LiteRT-friendly upsampling and attention
# ---------------------------------------------------------------------------
_orig = {"up": UpSampleLayer.forward, "att": LiteMLA.forward}
_mats = {}


def _interp_matrix(n_in, n_out, mode):
    """linear operator of the original resize along one axis (bicubic, align_corners=False), obtained by resizing an identity matrix"""
    key = (n_in, n_out, mode)
    if key not in _mats:
        eye = torch.eye(n_in).view(1, n_in, n_in, 1).expand(1, n_in, n_in, 1).contiguous()   # [1, C=n_in, H=n_in, W=1]
        _mats[key] = F.interpolate(eye, size=(n_out, 1), mode=mode, align_corners=False)[0, :, :, 0].t().contiguous()   # [n_out, n_in]
    return _mats[key]


def _up(self, x):
    if not getattr(self, "_litert", False):
        return _orig["up"](self, x)
    if (self.size is not None and tuple(x.shape[-2:]) == tuple(self.size)) or self.factor == 1:
        return x
    if getattr(self, "_bicubic_mm", False) and self.mode == "bicubic" and self.size is not None:   # exact original bicubic as two small matmuls
        # exact bicubic as two 1x1 convolutions (the GPU delegate cannot prepare broadcasting BATCH_MATMUL): contract H as a channel axis, then W
        Mh = _interp_matrix(x.shape[-2], self.size[0], "bicubic").to(device=x.device, dtype=x.dtype)
        Mw = _interp_matrix(x.shape[-1], self.size[1], "bicubic").to(device=x.device, dtype=x.dtype)
        y = F.conv2d(x.permute(0, 2, 1, 3), Mh.view(Mh.shape[0], Mh.shape[1], 1, 1)).permute(0, 2, 1, 3)       # [B,C,n_out,W]
        return F.conv2d(y.permute(0, 3, 1, 2), Mw.view(Mw.shape[0], Mw.shape[1], 1, 1)).permute(0, 2, 3, 1)    # [B,C,n_out,m_out]
    return F.interpolate(x, size=tuple(self.size) if self.size else None, scale_factor=None if self.size else self.factor, mode="bilinear", align_corners=False)


def _att(self, x):
    # ReLU linear attention: out = (v k^T) q / (sum(k^T) q). Appending a ones row to v makes the last
    # output row equal to the denominator, so one matmul chain gives both.
    if not getattr(self, "_litert", False):
        return _orig["att"](self, x)
    qkv = self.qkv(x)
    qkv = torch.cat([qkv] + [op(qkv) for op in self.aggreg], dim=1)
    B, C, H, W = qkv.shape
    g = C // (3 * self.dim)
    d = self.dim
    qkv = qkv.reshape(B, g, 3 * d, H * W)
    q = F.relu(qkv[:, :, :d])
    k = F.relu(qkv[:, :, d:2 * d])
    v = qkv[:, :, 2 * d:]
    va = torch.cat([v, torch.ones_like(v[:, :, :1])], dim=2)
    oa = torch.matmul(torch.matmul(va, k.transpose(-1, -2)), q)
    return self.proj((oa[:, :, :d] / (oa[:, :, d:d + 1] + 1e-6)).reshape(B, -1, H, W))


UpSampleLayer.forward = _up
LiteMLA.forward = _att


def enable(model, on=True, bicubic_mm=False):
    for m in model.image_encoder.modules():
        if isinstance(m, (UpSampleLayer, LiteMLA)):
            m._litert = on
        if isinstance(m, UpSampleLayer):
            m._bicubic_mm = bicubic_mm
    return model


# ---------------------------------------------------------------------------
# 2. Mean-centering of the sensitive 1x1 reductions (fp16 cancellation fix)
# ---------------------------------------------------------------------------
from efficientvit.models.nn.ops import MBConv, FusedMBConv


class CenteredConv(torch.nn.Module):
    """conv(x - mu) with bias' = bias + W mu : identical function, but the fp16 partial sums no longer carry the large positive post-GELU mean."""

    def __init__(self, conv, mu):
        super().__init__()
        self.conv = conv
        self.register_buffer("mu", mu.float().view(1, -1, 1, 1))

    def forward(self, x):
        return self.conv(x - self.mu)


class ScaledConv(torch.nn.Module):
    """AWQ-style explicit per-input-channel scale: conv(x * inv_s) (weights of conv are already in the scaled space)"""

    def __init__(self, conv, s):
        super().__init__()
        self.conv = conv
        self.register_buffer("inv_s", (1.0 / s.float()).view(1, -1, 1, 1))

    def forward(self, x):
        return self.conv(x * self.inv_s)


@torch.no_grad()
def center_convs(model, X, stages=(3, 4), kinds=(MBConv,), neck=False):
    """X: preprocessed images (N,3,R,R). Replaces point_conv.conv of every MBConv in the given backbone stages by a CenteredConv."""
    blocks = {n: m for n, m in model.image_encoder.named_modules() if isinstance(m, kinds) and ((n.startswith("backbone.stages.") and int(n.split(".")[2]) in stages) or (neck and n.startswith("neck.middle")))}
    acc, cnt, hooks = {n: 0 for n in blocks}, 0, []
    inner = lambda m: m.point_conv.conv.conv if isinstance(m.point_conv.conv, ScaledConv) else m.point_conv.conv
    # per-channel mean of each point conv's input over the calibration images
    for n, m in blocks.items():
        hooks.append(inner(m).register_forward_hook(lambda mod, i, o, n=n: acc.__setitem__(n, acc[n] + i[0].double().mean(dim=(0, 2, 3)))))
    for i in range(0, len(X), 2):
        model.image_encoder(X[i:i + 2])
        cnt += 1
    for h in hooks:
        h.remove()
    # fold W mu into the bias and subtract mu from the input: same output, smaller partial sums
    for n, m in blocks.items():
        mu = acc[n] / cnt
        outer = m.point_conv.conv
        c = inner(m)
        w = c.weight.double().flatten(1)          # [out, in]
        c.bias.data = (c.bias.double() + w @ mu).float()
        if isinstance(outer, ScaledConv):
            outer.conv = CenteredConv(c, mu)
        else:
            m.point_conv.conv = CenteredConv(c, mu)
    return len(blocks)


# ---------------------------------------------------------------------------
# 3. fp16 storage simulation (for NPU-aware fine-tuning)
# ---------------------------------------------------------------------------
from efficientvit.models.nn.ops import ResidualBlock
import torch.nn as nn


def round16(x):
    return x + (x.half().float() - x).detach()      # fp16 rounding with straight-through gradient


_att_orig = LiteMLA.forward


def _att_sim(self, x):
    if not getattr(self, "_fp16sim", False):
        return _att_orig(self, x)
    r = round16
    qkv = self.qkv(x)
    qkv = torch.cat([qkv] + [op(qkv) for op in self.aggreg], dim=1)
    qkv = r(qkv)
    B, C, H, W = qkv.shape
    g = C // (3 * self.dim)
    d = self.dim
    qkv = qkv.reshape(B, g, 3 * d, H * W)
    q = F.relu(qkv[:, :, :d])
    k = F.relu(qkv[:, :, d:2 * d])
    v = qkv[:, :, 2 * d:]
    va = torch.cat([v, torch.ones_like(v[:, :, :1])], dim=2)
    vk = r(torch.matmul(va, k.transpose(-1, -2)))
    oa = r(torch.matmul(vk, q))
    return self.proj(r(oa[:, :, :d] / (oa[:, :, d:d + 1] + 1e-6)).reshape(B, -1, H, W))


LiteMLA.forward = _att_sim


def enable_fp16_sim(model, on=True):
    """round the output of every conv / GELU / ReLU / residual block / upsample to fp16 (what a float16 NPU graph stores between ops); attention internals via _att_sim"""
    handles = []
    for m in model.image_encoder.modules():
        if isinstance(m, LiteMLA):
            m._fp16sim = on
        if on and isinstance(m, (nn.Conv2d, nn.GELU, nn.ReLU, ResidualBlock, UpSampleLayer)):
            handles.append(m.register_forward_hook(lambda mod, i, o: round16(o) if torch.is_tensor(o) else o))
    return handles


# ---------------------------------------------------------------------------
# 4. Centering with a RUNTIME mean vector (a graph input), so a compiler cannot fold the subtraction into the bias
# ---------------------------------------------------------------------------
class MuHolder:
    mu_all = None


class RuntimeCenteredConv(torch.nn.Module):
    def __init__(self, conv, offset, n, holder):
        super().__init__()
        self.conv, self.offset, self.n, self.holder = conv, offset, n, holder

    def forward(self, x):
        return self.conv(x - self.holder.mu_all[self.offset:self.offset + self.n].view(1, -1, 1, 1))


@torch.no_grad()
def center_convs_runtime(model, X, holder, stages=(1, 2, 3, 4), kinds=(MBConv, FusedMBConv), neck=True):
    """like center_convs but the means are NOT constants: every block reads its slice of holder.mu_all (to be supplied as a model input). Returns the mu_all vector (float32)."""
    blocks = {n: m for n, m in model.image_encoder.named_modules() if isinstance(m, kinds) and ((n.startswith("backbone.stages.") and int(n.split(".")[2]) in stages) or (neck and n.startswith("neck.middle")))}
    acc, cnt, hooks = {n: 0 for n in blocks}, 0, []
    for n, m in blocks.items():
        hooks.append(m.point_conv.conv.register_forward_hook(lambda mod, i, o, n=n: acc.__setitem__(n, acc[n] + i[0].double().mean(dim=(0, 2, 3)))))
    for i in range(0, len(X), 2):
        model.image_encoder(X[i:i + 2])
        cnt += 1
    for h in hooks:
        h.remove()
    mus, off = [], 0
    for n, m in blocks.items():
        mu = acc[n] / cnt
        c = m.point_conv.conv
        c.bias.data = (c.bias.double() + c.weight.double().flatten(1) @ mu).float()
        m.point_conv.conv = RuntimeCenteredConv(c, off, mu.numel(), holder)
        off += mu.numel()
        mus.append(mu.float())
    return torch.cat(mus)


# ---------------------------------------------------------------------------
# 5. GELU variants: tail mask (shipped NPU fix), explicit tanh-GELU, sigmoid GELU
# ---------------------------------------------------------------------------
_gelu_orig = nn.GELU.forward


def _gelu_explicit(self, x):
    if getattr(self, "_tail", None) is not None:                                      # native Gelu with the far negative tail forced to zero
        return _gelu_orig(self, x) * (x > self._tail).to(x.dtype)
    if getattr(self, "_sigmoid", False):
        return x * torch.sigmoid(1.702 * x)      # fast sigmoid approximation of GELU (needs a short fine-tune)
    if not getattr(self, "_explicit", False):
        return _gelu_orig(self, x)
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


nn.GELU.forward = _gelu_explicit


def explicit_gelu(model, on=True, prefixes=None):
    """prefixes: e.g. ("backbone.stages.3", "neck") to restrict the explicit form to those modules"""
    for n, m in model.image_encoder.named_modules():
        if isinstance(m, nn.GELU):
            m._explicit = on and (prefixes is None or any(n.startswith(p) for p in prefixes))


def sigmoid_gelu(model, on=True, prefixes=None):
    for n, m in model.image_encoder.named_modules():
        if isinstance(m, nn.GELU):
            m._sigmoid = on and (prefixes is None or any(n.startswith(p) for p in prefixes))


def tail_clamp_gelu(model, thr=-4.0, prefixes=None, contains=None):
    """contains: extra substring that the module name must contain (e.g. 'depth_conv' or 'inverted_conv')"""
    for n, m in model.image_encoder.named_modules():
        if isinstance(m, nn.GELU):
            m._tail = thr if ((prefixes is None or any(n.startswith(p) for p in prefixes)) and (contains is None or contains in n)) else None
