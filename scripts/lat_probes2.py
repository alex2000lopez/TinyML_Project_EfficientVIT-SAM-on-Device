"""Latency probes for the stride-2 downsample MBConv blocks (stage 1-4 op_list.0).

The first search space left these four blocks out (hidden widths 512 / 1024 / 2048 / 6144), but
they turned out to be a large part of the GPU latency. Each probe halves the hidden channels of
one downsample block (magnitude ranking, multiples of 8); latency does not depend on the weights.
The measured timings (outputs/latency_probes2.csv: 34.4 -> 33.3 / 33.1 / 33.4 / 32.7 ms, all four
29.0 ms) were turned by hand into the "block_slope" entries of outputs/lat_slopes.json.

usage (from the project root):
    python scripts/lat_probes2.py
"""
import os
import sys

sys.path.insert(0, "scripts")
from modlib import *

OUT = os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "probe")   # probe models are written here
base = load_folded("cpu")
import torch.nn as nn

blocks = mb_blocks(base, skip_downsample=False)
ds = {n: b for n, b in blocks.items() if n.endswith("op_list.0.main")}
print({n: (type(b).__name__, b.point_conv.conv.in_channels) for n, b in ds.items()})


def make(tag, names, ratio):
    """Prune the given downsample blocks by `ratio` (keep the input columns of point_conv with the largest norm)."""
    m = load_folded("cpu")
    bl = mb_blocks(m, skip_downsample=False)
    for n in names:
        mod = bl[n]
        k = int(round(mod.point_conv.conv.in_channels * (1 - ratio) / 8)) * 8
        w = mod.point_conv.conv.weight.detach().float().flatten(1).norm(dim=0)
        prune_block(mod, torch.topk(w, k).indices.tolist())
    torch.save({"encoder": m.image_encoder}, f"{OUT}/{tag}.pt")
    print(tag, flush=True)


d = sorted(ds)
for i, n in enumerate(d):
    make(f"ds{i}_50", [n], 0.5)
make("dsall_50", d, 0.5)
