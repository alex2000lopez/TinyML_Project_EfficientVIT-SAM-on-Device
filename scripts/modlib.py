"""Structured compression utilities for the L0 encoder (Lab 2 pruning / Lab 3 search space).

What is in here
---------------
  * image transform (make_tf) and image reading (read_rgb), used by almost every script
  * block dropping (residual blocks with identity shortcut -> Identity)
  * hidden-channel pruning of MBConv / FusedMBConv blocks, with Wanda-style importance
    (|activation| x weight-column norm of the point conv)
  * distillation fine-tuning against the frozen fp32 512 px teacher
  * export to the fp16 phone GPU model (opset 20 fused GELU -> onnxsim -> fp16 with the
    long-reduction convs in fp32)
All models are BatchNorm-folded.

Library module (no command line). Scripts are run from the project root, so the data paths below
are relative to it. Many scripts do `from modlib import *`, so the path constants use underscore
names (not exported).
"""
import sys, os, copy, json, random, subprocess

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, torch, torch.nn as nn, cv2
from torchvision import transforms
from efficientvit.models.nn.ops import MBConv, FusedMBConv
from efficientvit.models.efficientvit.sam import SamResize, SamPad
from qlib import load_model, fold_batchnorm, rel_err

# Data paths (relative to the project root)
_COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
_COCO_IMAGES = "data/coco/val2017"
_EXTRA_IDS = "data/coco/extra_ids.json"   # 2000 extra COCO val2017 images outside the 500-image subset, used for distillation (get_coco_extra.py)
_EXTRA_IMAGES = "data/coco/extra"


def make_tf(R):
    """SAM preprocessing at resolution R: resize the longest side to R, normalize with the ImageNet mean/std, pad to R x R."""
    return transforms.Compose([SamResize(R), transforms.ToTensor(), transforms.Normalize(mean=[123.675 / 255, 116.28 / 255, 103.53 / 255], std=[58.395 / 255, 57.12 / 255, 57.375 / 255]), SamPad(R)])


def load_folded(device="cpu"):
    m = load_model(torch.device(device))
    fold_batchnorm(m)
    return m


# ---------------------------------------------------------------------------
# Block dropping
# ---------------------------------------------------------------------------
def block_refs(m):
    """name -> (container, index) for every droppable residual block"""
    e = m.image_encoder
    refs = {}
    for s, idxs in ((1, [1]), (2, [1]), (3, [1, 2, 3, 4]), (4, [1, 2, 3, 4])):
        for i in idxs:
            refs[f"s{s}.{i}"] = (e.backbone.stages[s].op_list, i)
    for i in range(4):
        refs[f"n.{i}"] = (e.neck.middle.op_list, i)
    return refs


def drop_blocks(m, names):
    refs = block_refs(m)
    for n in names:
        c, i = refs[n]
        c[i] = nn.Identity()


# ---------------------------------------------------------------------------
# Hidden-channel pruning
# ---------------------------------------------------------------------------
# An MBConv block is inverted_conv (1x1, C -> hidden) -> depth_conv (kxk depthwise) -> point_conv
# (1x1, hidden -> C). Removing a hidden channel removes one output of the first two convs and one
# input column of point_conv, so the block's input/output shape does not change.
def mb_blocks(m, skip_downsample=None):
    """name -> MBConv/FusedMBConv module (skipping stage downsample blocks and Identity-dropped ones)"""
    if skip_downsample is None:
        skip_downsample = not os.environ.get("DS")       # DS=1: the stride-2 downsample blocks (stage 1-4 op_list.0) join the search space
    out = {}
    for name, mod in m.image_encoder.named_modules():
        if isinstance(mod, (MBConv, FusedMBConv)):
            if skip_downsample and ".op_list.0." in name + "." and (name.startswith("backbone.stages.3") or name.startswith("backbone.stages.4") or name.startswith("backbone.stages.1") or name.startswith("backbone.stages.2")):
                continue
            out[name] = mod
    return out


def group_of(name):
    """Latency group of a block: 's1'..'s4' (backbone stage) or 'n' (neck)."""
    if name.startswith("backbone.stages."):
        return "s" + name.split(".")[2]
    if name.startswith("neck.middle"):
        return "n"
    return "other"


@torch.no_grad()
def hidden_scores(m, X):
    """Wanda-style channel importance of the hidden channels feeding each block's point_conv"""
    blocks = mb_blocks(m)
    acc = {}
    hooks = []
    for n, mod in blocks.items():
        acc[n] = None

        def hook(md, inp, out, n=n):
            a = inp[0].abs().mean(dim=(0, 2, 3)).float().cpu()
            acc[n] = a if acc[n] is None else acc[n] + a

        hooks.append(mod.point_conv.conv.register_forward_hook(hook))
    for i in range(0, len(X), 2):
        m.image_encoder(X[i:i + 2])
    for h in hooks:
        h.remove()
    # score of hidden channel j = mean |activation_j| x ||W[:, j]||
    scores = {}
    for n, mod in blocks.items():
        w = mod.point_conv.conv.weight.detach().float().cpu()              # [out, hidden, 1, 1]
        scores[n] = acc[n] * w.flatten(1).norm(dim=0)
    return scores


def _new_conv(old, idx_out=None, idx_in=None, groups=None):
    """A smaller copy of conv `old` that keeps only the output channels idx_out and/or input channels idx_in."""
    w = old.weight.data
    b = old.bias.data if old.bias is not None else None
    if idx_out is not None:
        w = w[idx_out]
        b = b[idx_out] if b is not None else None
    if idx_in is not None:
        w = w[:, idx_in]
    g = old.groups if groups is None else groups
    c = nn.Conv2d(w.shape[1] * g, w.shape[0], old.kernel_size, old.stride, old.padding, old.dilation, g, bias=b is not None).to(w.device)
    c.weight.data.copy_(w)
    if b is not None:
        c.bias.data.copy_(b)
    return c


def prune_block(mod, keep):
    """Physically remove the hidden channels not in `keep` from an MBConv / FusedMBConv block."""
    keep = torch.as_tensor(sorted(keep), dtype=torch.long, device=mod.point_conv.conv.weight.device)
    if isinstance(mod, MBConv):
        mod.inverted_conv.conv = _new_conv(mod.inverted_conv.conv, idx_out=keep)
        mod.depth_conv.conv = _new_conv(mod.depth_conv.conv, idx_out=keep, groups=len(keep))
    else:
        mod.spatial_conv.conv = _new_conv(mod.spatial_conv.conv, idx_out=keep)
    mod.point_conv.conv = _new_conv(mod.point_conv.conv, idx_in=keep)


def apply_prune(m, ratios, scores):
    """ratios: {'s1': r, 's2': r, 's3': r, 's4': r, 'n': r}; returns plan {block: kept indices}"""
    plan = {}
    for n, mod in mb_blocks(m).items():
        r = ratios.get(group_of(n), 0.0)
        if r <= 0 or n not in scores:
            continue
        hidden = scores[n].numel()
        k = max(8, int(round(hidden * (1 - r))))
        keep = torch.topk(scores[n], k).indices.sort().values.tolist()
        prune_block(mod, keep)
        plan[n] = keep
    return plan


def apply_plan(m, plan):
    blocks = mb_blocks(m)
    for n, keep in plan.items():
        prune_block(blocks[n], keep)


# ---------------------------------------------------------------------------
# Build / count
# ---------------------------------------------------------------------------
def build(drop=(), ratios=None, X_stats=None, device="cpu"):
    m = load_folded(device)
    sc = hidden_scores(m, X_stats) if (ratios and any(v > 0 for v in ratios.values())) else None
    plan = apply_prune(m, ratios, sc) if sc is not None else {}
    drop_blocks(m, drop)
    return m, plan


def n_params(m):
    return sum(p.numel() for p in m.image_encoder.parameters())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# subset_ids.json is a fixed list of COCO val2017 ids: ids[:100] are the training core / calibration
# images, ids[100:500] are the 400 held-out evaluation images.
def load_paths(ids_file="data/coco/subset_ids.json"):
    from pycocotools.coco import COCO

    coco = COCO(_COCO_ANNOTATIONS)
    ids = json.load(open(ids_file))
    return coco, ids


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def aug(img):
    """Light augmentation for distillation: random flip, crop (70-100 %) and brightness/contrast."""
    if random.random() < 0.5:
        img = img[:, ::-1]
    h, w = img.shape[:2]
    f = random.uniform(0.7, 1.0)
    ch, cw = int(h * f), int(w * f)
    y, x = random.randint(0, h - ch), random.randint(0, w - cw)
    img = img[y:y + ch, x:x + cw]
    img = np.clip(img.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-15, 15), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


class Data:
    """Distillation data: 100 core images + n_extra COCO train images (90 % of samples), and 16 held-out images."""

    def __init__(self, n_extra=2000):
        coco = __import__("pycocotools.coco", fromlist=["COCO"]).COCO(_COCO_ANNOTATIONS)
        self.coco = coco
        ids = json.load(open("data/coco/subset_ids.json"))
        self.fn = lambda i: f"{_COCO_IMAGES}/{coco.imgs[i]['file_name']}"
        self.train_core = [read_rgb(self.fn(i)) for i in ids[:100]]
        self.held = [read_rgb(self.fn(i)) for i in ids[100:116]]
        self.held_ids = ids[100:116]
        eids = json.load(open(_EXTRA_IDS))[:n_extra] if n_extra else []
        self.extra = [f"{_EXTRA_IMAGES}/{coco.imgs[i]['file_name']}" for i in eids]

    def sample(self):
        if self.extra and random.random() < 0.9:
            return read_rgb(random.choice(self.extra))
        return random.choice(self.train_core)


# ---------------------------------------------------------------------------
# Distillation against the frozen fp32 teacher
# ---------------------------------------------------------------------------
_teacher = {}


def teacher(device):
    if device not in _teacher:
        t = load_folded(device).eval()
        for p in t.parameters():
            p.requires_grad = False
        _teacher[device] = t
    return _teacher[device]


@torch.no_grad()
def held_error(student, data, R, device):
    """Relative L2 error of the student's embeddings vs the teacher's on the 16 held-out images."""
    tf_s, tf_t = make_tf(R), make_tf(512)
    t = teacher(device)
    es = torch.cat([student.image_encoder(tf_s(i).unsqueeze(0).float().to(device)) for i in data.held])
    et = torch.cat([t.image_encoder(tf_t(i).unsqueeze(0).float().to(device)) for i in data.held])
    return rel_err(et, es)


def distill(student, data, R, steps, lr=5e-6, bs=4, device="mps", log=None):
    """embedding distillation against the frozen fp32 512 px teacher; returns final held-out embedding error"""
    tf_s, tf_t = make_tf(R), make_tf(512)
    t = teacher(device)
    params = [p for p in student.image_encoder.parameters()]
    for p in params:
        p.requires_grad = True
    # AdamW with a cosine learning-rate decay to 0 over `steps`
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(s, steps) / max(steps, 1))))
    student.image_encoder.train()
    for mod in student.image_encoder.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
    for step in range(1, steps + 1):
        imgs = [aug(data.sample()) for _ in range(bs)]
        xs = torch.cat([tf_s(i).unsqueeze(0).float() for i in imgs]).to(device)
        xt = torch.cat([tf_t(i).unsqueeze(0).float() for i in imgs]).to(device)
        with torch.no_grad():
            tgt = t.image_encoder(xt)
        # normalized MSE: ||student - teacher||^2 / ||teacher||^2
        loss = (student.image_encoder(xs) - tgt).pow(2).mean() / tgt.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if log and step % 100 == 0:
            log(f"   step {step}/{steps} loss {loss.item():.3e}")
    student.image_encoder.eval()
    return held_error(student, data, R, device)
