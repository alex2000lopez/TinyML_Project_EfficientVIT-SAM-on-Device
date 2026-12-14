"""Prune an encoder checkpoint further by replaying NetAdapt history iterations (block, channels removed).

Why this exists
---------------
After the intermediate checkpoints were lost, the 70 % model was rebuilt from the recovered 85 % checkpoint by
replaying iterations 9-15 of the latency-aware NetAdapt history (outputs/pruning/netadaptlat_history.json),
then distilled again (distill_prompt.py). This is how the shipped 70 % encoder was made.

How
---
One shot, in history order: Wanda-style ranking (|activation| x weight-column norm of the point
conv) + bias compensation with the mean of the removed channels, exactly as netadapt_lat.py's
prune_block_to, but without its short fine-tunes (the result is distilled afterwards).

usage (from the project root):
    python scripts/prune_to_history.py in.pt out.pt history.json first_iter last_iter
    e.g. nal85 (after iter 8) -> nal70 widths: 9 15
"""
import sys, json

sys.path.insert(0, "scripts")
from prunelab import *

inp, out, hist, i0, i1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
m = copy.deepcopy(load_folded("cpu"))
m.image_encoder = torch.load(inp, map_location="cpu", weights_only=False)["encoder"].float()
m = m.to(DEV).eval()
data = Data(n_extra=0)
tf = make_tf(512)
X = torch.cat([tf(i).unsqueeze(0).float() for i in data.train_core[:16]]).to(DEV)


@torch.no_grad()
def prune_block_to(name, k):
    """Keep the k highest-scoring hidden channels of block `name` and fold the removed ones' mean into the bias."""
    mod = mb_blocks(m, skip_downsample=False)[name]
    sa, sm = [], []

    def hk(md, i, o):
        sa.append(i[0].abs().mean(dim=(0, 2, 3)).float().cpu())
        sm.append(i[0].mean(dim=(0, 2, 3)).float().cpu())

    h = mod.point_conv.conv.register_forward_hook(hk)
    for j in range(0, 16, 2):
        m.image_encoder(X[j:j + 2])
    h.remove()
    w = mod.point_conv.conv.weight.detach().float().cpu()
    score = torch.stack(sa).mean(0) * w.flatten(1).norm(dim=0)
    mean = torch.stack(sm).mean(0)
    keep = torch.topk(score, k).indices.sort().values.tolist()
    gone = torch.tensor(sorted(set(range(w.shape[1])) - set(keep)), dtype=torch.long)
    pc = mod.point_conv.conv
    pc.bias.data += (w[:, gone, 0, 0] @ mean[gone]).to(pc.bias.device, pc.bias.dtype)
    prune_block(mod, keep)


print(f"start params {n_params(m) / 1e6:.2f} M held {held_error(m, data, 512, DEV):.4f}", flush=True)
for x in json.load(open(hist)):
    if i0 <= x["iter"] <= i1:
        b = mb_blocks(m, skip_downsample=False)[x["block"]]
        k = b.point_conv.conv.in_channels - x["removed"]
        prune_block_to(x["block"], k)
        print(f"iter {x['iter']}: {x['block']} -> {k} channels", flush=True)
print(f"done params {n_params(m) / 1e6:.2f} M held {held_error(m, data, 512, DEV):.4f}", flush=True)
torch.save({"encoder": m.image_encoder.cpu(), "res": 512}, out)
