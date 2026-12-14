"""Prune with a policy (bias-compensated, Wanda ranking) and distil against the fp32 teacher.

For the shipped models the "method" is netadaptlat: the snapshot written by netadapt_lat.py
(already pruned and briefly fine-tuned) is loaded and distilled for 8000 steps (lr 2e-5), which
gave the latency-aware 85 % model nal85_s8000 (78.22 / 54.98).
For uniform / sens / evo / amc the policy comes from outputs/pruning/policies_{method}.json.
Distillation = normalized embedding MSE vs the frozen fp32 teacher (modlib.distill).

Outputs: <SCR>/{method}[rt]_{budget}{TAG}.pt and one row in outputs/pruning/retrain_results.jsonl.

usage (from the project root):
    python scripts/retrain_policy.py method budget steps [lr=2e-5]
    e.g. TAG=_s8000 python scripts/retrain_policy.py netadaptlat 0.85 8000 2e-5
env: R (512), TAG (''), SEED (0), NOCOMP (no bias compensation)
"""
import os
os.makedirs("outputs/pruning", exist_ok=True)
import sys, time

sys.path.insert(0, "scripts")
from prunelab import *

# Paths (relative to the project root unless absolute)
POLICY_DIR = "outputs/pruning"
RESULTS_JSONL = "outputs/pruning/retrain_results.jsonl"

method, b, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-5
import os
SCR = os.path.join(os.environ.get("TINYML_WORK", os.path.expanduser("~/tinyml_work")), "prune")   # pruning snapshots in, checkpoints out

R = int(os.environ.get("R", "512"))
TAG = os.environ.get("TAG", "")
SEED = int(os.environ.get("SEED", "0"))
NOCOMP = bool(os.environ.get("NOCOMP"))
lab = Lab()
data = Data(n_extra=N_TRAIN_EXTRA)
t0 = time.time()
random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Step 1: the pruned starting point
# ---------------------------------------------------------------------------
if method.startswith("netadapt"):                      # snapshot produced by netadapt.py (already pruned + briefly fine-tuned)
    snap = torch.load(f"{SCR}/{method}_{int(round(float(b) * 100))}.pt", weights_only=False)
    m = copy.deepcopy(lab.base).to(lab.dev)
    m.image_encoder = snap["encoder"].to(lab.dev).eval()
    pol = {}
else:
    pol = json.load(open(f"{POLICY_DIR}/policies_{method}.json"))[b]["policy"]
    m = lab.build(pol, compensate=not NOCOMP)
r = {"tag": TAG, "seed": SEED, "nocomp": NOCOMP, "method": method, "budget": float(b), "macs_frac": lab.macs_frac(pol) if pol else snap["macs_frac"], "steps": steps, "lr": lr, "proxy_before": lab.proxy_error(m), "R": R, "held_before": held_error(m, data, R, lab.dev)}


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {method}@{b}: {s}", flush=True)


log(f"start macs {r['macs_frac']:.3f} proxy {r['proxy_before']:.3f}")

# ---------------------------------------------------------------------------
# Step 2: distillation, then save the checkpoint and the result row
# ---------------------------------------------------------------------------
r["held_after"] = distill(m, data, R, steps, lr=lr, device=lab.dev, log=log)
r["proxy_after"] = lab.proxy_error(m)
r["minutes"] = round((time.time() - t0) / 60, 1)
r["params_M"] = n_params(m) / 1e6
torch.save({"encoder": m.image_encoder, "policy": pol}, f"{SCR}/{method}{'rt' if method.startswith('netadapt') else ''}_{b}{TAG}.pt")
open(RESULTS_JSONL, "a").write(json.dumps(r) + "\n")
log(f"done {r}")
