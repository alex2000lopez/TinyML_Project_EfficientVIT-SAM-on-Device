"""Latency-aware NetAdapt: prune the encoder step by step against MEASURED phone latency.

Why
---
Pruning by MACs bought little phone latency (40 % fewer MACs gave only -18 % on the GPU and -20 %
on the NPU). Here the resource is the measured phone GPU latency instead: a linear model with
ms-per-hidden-channel slopes per group (and per downsample block), from outputs/lat_slopes.json
(lat_probes.py / lat_probes2.py / lat_probes.sh / fit_slopes.py). Every block is pruned in
multiples of 8 channels (GPU channel packing), and with DS=1 the stride-2 downsample blocks are
part of the search space. Budgets are fractions of the original latency.

The loop (NetAdapt, Yang et al. 2018)
-------------------------------------
Each iteration lowers the latency budget by `delta` x total. For every prunable block we remove
just enough hidden channels to meet the new budget (Wanda ranking + bias compensation), run a
short distillation fine-tune and measure the proxy error. We keep the block whose candidate has
the lowest error. A snapshot is saved each time a budget in BUD is reached; retrain_policy.py then
distils it for 8000 steps.
The shipped 85 % model is the 0.85 snapshot of `DS=1 python scripts/netadapt_lat.py 0.02` (delta 0.02,
60 short steps; the delta is inferred from its history outputs/pruning/netadaptlat_history.json, which
drops ~0.0205 per iteration: 0.85 is reached at iteration 8, 0.70 at iteration 15).
Note the stale default: without arguments delta is 0.025.

Note: the variable and log names still say "macs" (the code was adapted from netadapt.py); here
they are milliseconds.

usage (from the project root):
    DS=1 python scripts/netadapt_lat.py [delta=0.025] [short_steps=60] [resume_snapshot.pt]
env: BUD (budgets, default 0.92,0.85,0.78,0.70), TAG (suffix of the outputs), DS=1 (include downsample blocks)
"""
import os
os.makedirs("outputs/pruning", exist_ok=True)
import sys, time, math

sys.path.insert(0, "scripts")
from prunelab import *

# Paths (relative to the project root unless absolute)
SLOPES_JSON = "outputs/lat_slopes.json"
HISTORY_DIR = "outputs/pruning"

delta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.025
short = int(sys.argv[2]) if len(sys.argv) > 2 else 60
import os
SCR = os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "prune")   # where the pruning snapshots are written and read

BUD = [float(x) for x in os.environ.get("BUD", "0.92,0.85,0.78,0.70").split(",")]
TAG = os.environ.get("TAG", "")
lab = Lab()
data = Data(n_extra=N_TRAIN_EXTRA)
dev = lab.dev
t0 = time.time()


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


# ---------------------------------------------------------------------------
# Building blocks: prune one block to k channels, short fine-tune
# ---------------------------------------------------------------------------
@torch.no_grad()
def prune_block_to(m, name, k):
    """Keep the k highest-scoring hidden channels (|activation| x weight norm) and fold the removed ones' mean into the bias."""
    mod = mb_blocks(m)[name]
    sa, sm, hooks = [], [], []

    def hk(md, i, o):
        sa.append(i[0].abs().mean(dim=(0, 2, 3)).float().cpu())
        sm.append(i[0].mean(dim=(0, 2, 3)).float().cpu())

    h = mod.point_conv.conv.register_forward_hook(hk)
    for i in range(0, 16, 2):
        m.image_encoder(lab.X[i:i + 2])
    h.remove()
    w = mod.point_conv.conv.weight.detach().float().cpu()
    score = torch.stack(sa).mean(0) * w.flatten(1).norm(dim=0)
    mean = torch.stack(sm).mean(0)
    keep = torch.topk(score, k).indices.sort().values.tolist()
    gone = torch.tensor(sorted(set(range(w.shape[1])) - set(keep)), dtype=torch.long)
    pc = mod.point_conv.conv
    pc.bias.data += (w[:, gone, 0, 0] @ mean[gone]).to(pc.bias.device, pc.bias.dtype)
    prune_block(mod, keep)


def cur_hidden(m):
    return {n: mod.point_conv.conv.in_channels for n, mod in mb_blocks(m).items()}


def macs_of(h):
    # predicted latency (ms) of a model with hidden widths h
    return lab._fixed + sum(lab.coef[n] * h[n] for n in h)


def short_finetune(m, steps):
    """A few distillation steps so that candidates are compared after a little recovery (NetAdapt's short-term fine-tune)."""
    m.image_encoder.train()
    for mod in m.image_encoder.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
    params = list(m.image_encoder.parameters())
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.0)
    tf = make_tf(512)
    for s in range(steps):
        imgs = [aug(data.sample()) for _ in range(4)]
        xs = torch.cat([tf(i).unsqueeze(0).float() for i in imgs]).to(dev)
        with torch.no_grad():
            tgt = lab.teacher.image_encoder(xs)
        loss = (m.image_encoder(xs) - tgt).pow(2).mean() / tgt.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    m.image_encoder.eval()


# ---------------------------------------------------------------------------
# Latency model: replace the Lab's MAC coefficients by measured ms per hidden channel
# ---------------------------------------------------------------------------
SL = json.load(open(SLOPES_JSON))       # {"total_ms":..., "slope":{group: ms per hidden channel}}
for n in lab.names:
    lab.coef[n] = SL.get("block_slope", {}).get(n, SL["slope"][group_of(n)])      # ms per hidden channel of that block
lab._fixed = SL["total_ms"] - sum(lab.coef[n] * lab.hidden[n] for n in lab.names)
lab.total_macs = SL["total_ms"]
m = copy.deepcopy(lab.base).to(dev).eval()
total = lab.total_macs
hist = []
if len(sys.argv) > 3:                       # resume from a snapshot
    snap = torch.load(sys.argv[3], weights_only=False)
    m.image_encoder = snap["encoder"].to(dev).eval()
    log(f"resumed from {sys.argv[3]} at macs {snap['macs_frac']:.3f}")
    BUD = [b for b in BUD if b < snap["macs_frac"] - 1e-6]
targets = sorted(BUD, reverse=True)

# ---------------------------------------------------------------------------
# NetAdapt loop
# ---------------------------------------------------------------------------
it = 0
while targets:
    it += 1
    h = cur_hidden(m)
    goal = macs_of(h) - delta * total
    best = None
    # one candidate per block: remove just enough channels (multiple of 8) of that block to reach the goal
    for n in lab.names:
        if lab.coef[n] < 1e-5:
            continue
        remove = int(math.ceil((macs_of(h) - goal) / lab.coef[n] / 8) * 8)
        if h[n] - remove < 8:
            continue
        c = copy.deepcopy(m)
        prune_block_to(c, n, h[n] - remove)
        short_finetune(c, short)
        e = lab.proxy_error(c)
        if best is None or e < best[0]:
            best = (e, n, c, remove)
    if best is None:
        log("no feasible candidate")
        break
    # keep the candidate with the lowest proxy error
    e, n, m, remove = best
    fr = macs_of(cur_hidden(m)) / total
    hist.append({"iter": it, "block": n, "removed": remove, "proxy": e, "macs_frac": fr})
    log(f"iter {it}: pruned {n.replace('backbone.', '')} by {remove} -> macs {fr:.3f}, proxy {e:.4f} ({(time.time()-t0)/60:.1f} min)")
    if fr <= targets[0] + 1e-9:
        b = targets.pop(0)
        torch.save({"encoder": m.image_encoder, "hidden": cur_hidden(m), "proxy": e, "macs_frac": fr}, f"{SCR}/netadaptlat{TAG}_{int(round(b*100))}.pt")
        log(f"saved snapshot for budget {b}")
json.dump(hist, open(f"{HISTORY_DIR}/netadaptlat_history{TAG}.json", "w"), indent=1)
log("done")
