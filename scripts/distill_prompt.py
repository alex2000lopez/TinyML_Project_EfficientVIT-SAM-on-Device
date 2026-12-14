"""Prompt-in-the-loop distillation (EdgeSAM-style), optionally with quantization-aware training (QAT).

What it does
------------
The student encoder is trained against the frozen fp32 512 px teacher with two losses:
  1. embedding loss: normalized MSE between student and teacher image embeddings (as before);
  2. mask loss (weight LAMBDA): both embeddings go through the frozen SAM prompt encoder + mask
     decoder with COCO box / centre-click / random-click prompts taken from the training images,
     and the student's low-res mask logits must match the teacher's (soft BCE + dice).
Only prompt *locations* come from the annotations; the targets are the teacher's own logits, so no
labels are used. On the 85 % model this gave a small but robust gain over embedding-only training
(+0.22 box, +0.27 click centre / random, 3 seeds); both shipped encoders were trained this way
(4000 steps, lr 1e-5, LAMBDA=1).

Optional weight QAT
-------------------
  WQ=4 (or 8)  : weight QAT. Every groups=1 conv weight is fake-quantized per output channel
                 (symmetric, learnable LSQ-style scale, straight-through rounding), initialized
                 from the GPTQ weights and scales. The saved weights are exactly on the int grid and
                 the scales are saved for snap_qdq.py. This is the "all int4 + QAT" model.

Inputs / outputs
----------------
    in.pt   {"encoder": module}
    out.pt  {"encoder": module, "res": 512, "wq": .., "wq_scales": .., "wq_bits": ..}
    one result line appended to ~/tinyml_work/logs/distill_results.jsonl

usage (from the project root):
    python scripts/distill_prompt.py in.pt out.pt steps [lr=1e-5]
env: LAMBDA (1.0; mask-loss weight, 0 = embedding-only control), NP (3 prompts per image), SEED (0), LOGE (100),
     WQ, WQ_REF, WQ_INIT, WQ_INIT8, WQ_BITS (weight QAT), SLR (learning-rate factor of the weight scales)
"""
import sys, os, time, json, random

sys.path.insert(0, "scripts")
from prunelab import *
from pycocotools import mask as mu

# Paths (relative to the project root)
SUBSET_IDS = "data/coco/subset_ids.json"
EXTRA_IDS = "data/coco/extra_ids.json"
EXTRA_IMAGES = "data/coco/extra"

inp, out, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-5
LAM = float(os.environ.get("LAMBDA", "1.0"))
NP = int(os.environ.get("NP", "3"))
SEED = int(os.environ.get("SEED", "0"))
BS = 4
R = 512
LOGE = int(os.environ.get("LOGE", "100"))
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
t0 = time.time()

# ---------------------------------------------------------------------------
# Step 1: student model (full SAM with the student's image encoder)
# ---------------------------------------------------------------------------
m = copy.deepcopy(load_folded("cpu"))
m.image_encoder = torch.load(inp, map_location="cpu", weights_only=False)["encoder"].float()
m = m.to(DEV)

# ---------------------------------------------------------------------------
# Step 2: data (training images with at least one object > 500 px) and the frozen prompt path
# ---------------------------------------------------------------------------
data = Data(n_extra=N_TRAIN_EXTRA)
coco = data.coco
t = teacher(DEV)
for p in list(m.prompt_encoder.parameters()) + list(m.mask_decoder.parameters()):
    p.requires_grad = False
ids = json.load(open(SUBSET_IDS))[:100] + json.load(open(EXTRA_IDS))[:N_TRAIN_EXTRA]
path = lambda i: data.fn(i) if os.path.exists(data.fn(i)) else f"{EXTRA_IMAGES}/{coco.imgs[i]['file_name']}"
anns = {i: [a for a in coco.loadAnns(coco.getAnnIds(imgIds=i, iscrowd=False)) if a["area"] > 500] for i in ids}
ids = [i for i in ids if anns[i]]
L = m.image_size[0]
tf = make_tf(R)


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


log(f"{len(ids)} prompt images, lambda {LAM}, NP {NP}, lr {lr}, held before {held_error(m, data, R, DEV):.4f}")


def sample():
    """One augmented training image and up to NP prompts: 40 % boxes, 30 % centre clicks, 30 % random clicks (in model coordinates)."""
    i = random.choice(ids)
    img = read_rgb(path(i))
    h, w = img.shape[:2]
    flip = random.random() < 0.5
    if flip:
        img = np.ascontiguousarray(img[:, ::-1])
    img = np.clip(img.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-15, 15), 0, 255).astype(np.uint8)
    s = L / max(h, w)
    boxes, pts = [], []
    for a in random.sample(anns[i], min(NP, len(anns[i]))):
        x, y, bw, bh = a["bbox"]
        mk = coco.annToMask(a)
        if flip:
            x = w - x - bw
            mk = mk[:, ::-1]
        kind = random.random()
        if kind < 0.4:
            boxes.append([x * s, y * s, (x + bw) * s, (y + bh) * s])
        else:
            yy, xx = np.nonzero(mk)
            if kind < 0.7:                                    # centre click: mask pixel closest to the mask centroid
                k = int(np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2))
            else:
                k = random.randrange(len(yy))
            pts.append([xx[k] * s, yy[k] * s])
    return img, boxes, pts


def dec(emb, boxes, pts):
    """low-res logits for the box prompts (single mask) and click prompts (3 masks), concatenated along the mask axis per prompt"""
    outs = []
    if boxes:
        b = torch.tensor(boxes, dtype=torch.float32, device=DEV)
        sp, de = m.prompt_encoder(points=None, boxes=b, masks=None)
        lo, _ = m.mask_decoder(image_embeddings=emb, image_pe=m.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False)
        outs.append(lo.flatten(0, 1))
    if pts:
        c = torch.tensor(pts, dtype=torch.float32, device=DEV)[:, None]
        l = torch.ones(len(pts), 1, dtype=torch.int64, device=DEV)
        sp, de = m.prompt_encoder(points=(c, l), boxes=None, masks=None)
        lo, _ = m.mask_decoder(image_embeddings=emb, image_pe=m.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=True)
        outs.append(lo.flatten(0, 1))
    return torch.cat(outs)


def mask_loss(s, tl):
    """Soft BCE + dice between student logits s and teacher logits tl (teacher probabilities as soft targets)."""
    p = torch.sigmoid(tl)
    bce = F.binary_cross_entropy_with_logits(s, p)
    q = torch.sigmoid(s)
    dice = 1 - (2 * (q * p).flatten(1).sum(1) + 1) / (q.flatten(1).sum(1) + p.flatten(1).sum(1) + 1)
    return bce + dice.mean()


import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Step 3 (optional): weight QAT
# ---------------------------------------------------------------------------
# env WQ=4 fake-quantizes every groups=1 conv weight (per-channel symmetric, learnable scale, straight-through rounding).
#      WQ_REF = fp32 ONNX of this encoder (to match convs by value), WQ_INIT = GPTQ ONNX of it (initial latent weights + <WQ_INIT>.scales.npz)
WQ = int(os.environ.get("WQ", 0))
QCONV = {}
if WQ:
    import torch.nn.utils.parametrize as PZ, onnx
    from onnx import numpy_helper

    class FQ(nn.Module):
        """Weight fake quantizer: w -> round(w / s) * s with a learnable per-channel scale s (straight-through estimator)."""

        def __init__(self, s0, bits):
            super().__init__()
            self.s = nn.Parameter(s0.reshape(-1, 1, 1, 1).clone().float())
            self.qx = 2 ** (bits - 1) - 1

        def forward(self, w):
            sc = self.s.abs().clamp_min(1e-8)
            x = w / sc
            # forward: rounded and clipped value; backward: identity (STE), so both w and s get gradients
            return (x + (torch.clamp(torch.round(x), -self.qx - 1, self.qx) - x).detach()) * sc

    # mixed precision: WQ_BITS = bits.json (ONNX weight name -> bits); 8-bit convs start from WQ_INIT8 (GPTQ 8-bit ONNX)
    WB = json.load(open(os.environ["WQ_BITS"])) if os.environ.get("WQ_BITS") else {}
    GI8 = {i.name: numpy_helper.to_array(i) for i in onnx.load(os.environ["WQ_INIT8"]).graph.initializer} if os.environ.get("WQ_INIT8") else {}
    GS8 = dict(np.load(os.environ["WQ_INIT8"] + ".scales.npz")) if os.environ.get("WQ_INIT8") else {}
    QB = {}
    RI = {i.name: numpy_helper.to_array(i) for i in onnx.load(os.environ["WQ_REF"]).graph.initializer} if os.environ.get("WQ_REF") else {}
    GI = {i.name: numpy_helper.to_array(i) for i in onnx.load(os.environ["WQ_INIT"]).graph.initializer} if os.environ.get("WQ_INIT") else {}
    GS = dict(np.load(os.environ["WQ_INIT"] + ".scales.npz")) if os.environ.get("WQ_INIT") else {}
    nin = 0
    for name, c in m.image_encoder.named_modules():
        if not (isinstance(c, nn.Conv2d) and c.groups == 1):
            continue
        # find this conv's ONNX weight by value, to look up its bits and GPTQ initialization
        w = c.weight.detach().cpu().numpy()
        key = next((k for k, v in RI.items() if v.shape == w.shape and np.abs(v - w).max() < 1e-6), None)
        b = WB.get(key, WQ) if key is not None else WQ
        QB[name] = b
        gi, gs = (GI8, GS8) if b == 8 and GS8 else (GI, GS)
        if key is not None and key in gs and len(gs[key]) == w.shape[0]:
            c.weight.data = torch.from_numpy(gi[key]).to(c.weight.device)
            s0 = torch.from_numpy(gs[key])
            nin += 1
        else:
            s0 = c.weight.detach().abs().flatten(1).amax(1).cpu() / (2 ** (b - 1) - 1)
        PZ.register_parametrization(c, "weight", FQ(s0.to(c.weight.device), b))
        QCONV[name] = c
    log(f"QAT: {len(QCONV)} convs fake-quantized ({sum(v == 4 for v in QB.values())} int4, {sum(v == 8 for v in QB.values())} int8), {nin} initialized from GPTQ")

# ---------------------------------------------------------------------------
# Step 4: optimizer (separate learning rates for the weights and the weight-quantization scales)
# ---------------------------------------------------------------------------
params = list(m.image_encoder.parameters())
for p in params:
    p.requires_grad = True
# weights at lr, learnable weight-quantization scales (the ".s" parameters of the QAT parametrization) at lr * SLR
sp = [p for n, p in m.image_encoder.named_parameters() if n.endswith(".s")]
wp = [p for n, p in m.image_encoder.named_parameters() if not n.endswith(".s")]
opt = torch.optim.AdamW([{"params": wp}] + ([{"params": sp, "lr": lr * float(os.environ.get("SLR", 0.1))}] if sp else []), lr=lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / max(steps, 1))))   # 300-step warmup avoids the Adam cold-start jump

# ---------------------------------------------------------------------------
# Step 5: training loop
# ---------------------------------------------------------------------------
m.image_encoder.train()
ae = am = 0.0
for step in range(1, steps + 1):
    batch = [sample() for _ in range(BS)]
    x = torch.cat([tf(b[0]).unsqueeze(0).float() for b in batch]).to(DEV)
    with torch.no_grad():
        te = t.image_encoder(x)
    se = m.image_encoder(x)
    le = (se - te).pow(2).mean() / te.pow(2).mean()
    lm = torch.zeros((), device=DEV)
    if LAM > 0:
        for j, (_, bx, pt) in enumerate(batch):
            if not bx and not pt:
                continue
            with torch.no_grad():
                tl = dec(te[j:j + 1], bx, pt)
            lm = lm + mask_loss(dec(se[j:j + 1], bx, pt), tl) / BS
    loss = le + LAM * lm
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    ae += le.item()
    am += float(lm)
    if step % LOGE == 0:
        log(f"step {step}/{steps} emb {ae / LOGE:.4f} mask {am / LOGE:.4f}")
        ae = am = 0.0
m.image_encoder.eval()
he = held_error(m, data, R, DEV)

# ---------------------------------------------------------------------------
# Step 6: save (QAT weights baked onto the int grid, scales kept for snap_qdq.py)
# ---------------------------------------------------------------------------
QS = {}
for name, c in QCONV.items():   # bake the quantized weights in (exactly on the int grid) and keep the scales for the QDQ export
    QS[name] = c.parametrizations.weight[0].s.detach().abs().flatten().cpu().numpy()
    PZ.remove_parametrizations(c, "weight", leave_parametrized=True)
torch.save({"encoder": m.image_encoder.cpu(), "res": R, "wq": WQ, "wq_scales": QS, "wq_bits": QB if WQ else {}}, out)
r = {"in": inp, "out": out, "steps": steps, "lr": lr, "lambda": LAM, "wq": WQ, "np": NP, "held_after": he, "minutes": round((time.time() - t0) / 60, 1)}
RD = os.path.expanduser("~/tinyml_work/logs")
os.makedirs(RD, exist_ok=True)
open(f"{RD}/distill_results.jsonl", "a").write(json.dumps(r) + "\n")
log(f"done {r}")
