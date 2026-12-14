"""Build probe encoders to measure the phone GPU latency per prunable group (step 1 of latency-aware pruning).

Why
---
Pruning by MACs bought little latency (40 % fewer MACs gave only -18 % on the GPU), because the
latency is dominated by per-layer overhead and by blocks the MAC count does not weight correctly.
So we *measure* how much each group of blocks costs per hidden channel on the phone.
Each probe prunes one group (neck 'n', stages 's1'..'s4') by a ratio with Wanda ranking and no
retraining (latency does not depend on the weights). lat_probes.sh then exports every probe and
times it on the phone; fit_slopes.py turns the timings into ms-per-channel slopes.

Output: <PROBE_DIR>/<tag>.pt with {"encoder": module} (read by litert_pieces.py --enc).

usage (from the project root):
    python scripts/lat_probes.py
"""
import os
import sys

sys.path.insert(0, "scripts")
from prunelab import *

OUT = os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "probe")   # probe models are written here
os.makedirs(OUT, exist_ok=True)
lab = Lab()
# tag -> {group: prune ratio}; n50_odd checks the multiple-of-8 channel packing, all40 checks additivity
P = {"n50": {"n": .5}, "n75": {"n": .75}, "n25": {"n": .25}, "s1_50": {"s1": .5}, "s2_50": {"s2": .5}, "s3_50": {"s3": .5}, "s4_50": {"s4": .5}, "s4_75": {"s4": .75},
     "n50_odd": {"n": 0.4961}, "all40": {"n": .4, "s1": .4, "s2": .4, "s3": .4, "s4": .4}}
for tag, r in P.items():
    m = lab.build(group_policy(lab, r))
    torch.save({"encoder": m.image_encoder.cpu()}, f"{OUT}/{tag}.pt")
    print(tag, round(lab.macs_frac(group_policy(lab, r)), 3), flush=True)
