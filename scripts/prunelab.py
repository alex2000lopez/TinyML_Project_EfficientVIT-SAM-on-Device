"""Shared machinery for the pruning study (Lab 2 sensitivity scan, NetAdapt, evolutionary search, AMC).

A *policy* is {block_name: prune_ratio} over the prunable hidden-channel blocks of the BN-folded L0
encoder. The Lab object holds:
  * an analytic MAC model per block, as a function of the kept hidden channels
    (netadapt_lat.py overwrites it with measured phone latency per channel),
  * a Wanda-style channel ranking computed once (|activation| x weight-column norm), so applying a
    policy is just a top-k,
  * bias compensation: the mean contribution of the removed channels is folded into the point_conv
    bias. Without it, removing 25 % of the channels of a stage-3/4 block already destroys the
    embedding (error ~1.38); with it the same cut costs 0.05-0.2,
  * the proxy score = relative embedding error vs the fp32 teacher on a small fixed proxy set
    (images 1968..1999 of the COCO train extras, never used for retraining: retraining uses
    Data(n_extra=1968)). Note: these "extras" are COCO val2017 images outside the 500-image
    evaluation subset (get_coco_extra.py), not train2017 images.
All 512 px; embeddings compared on MPS.

Library module (no command line); run scripts from the project root. Many scripts do
`from prunelab import *`, so the path constants use underscore names.
"""
import sys, os, copy, json, random

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, torch, torch.nn as nn
from efficientvit.models.nn.ops import MBConv, FusedMBConv
from modlib import *

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
N_TRAIN_EXTRA = 1968   # extra images 0..1967 train, 1968.. are the proxy set

# Paths (relative to the project root)
_EXTRA_IDS = "data/coco/extra_ids.json"
_EXTRA_IMAGES = "data/coco/extra"


def proxy_images(n=32):
    d = Data(n_extra=0)
    eids = json.load(open(_EXTRA_IDS))[N_TRAIN_EXTRA:N_TRAIN_EXTRA + n]
    return [read_rgb(f"{_EXTRA_IMAGES}/{d.coco.imgs[i]['file_name']}") for i in eids]


class Lab:
    """holds teacher, proxy set, importance ranking, per-block MAC model"""

    def __init__(self, n_proxy=32, n_rank=16, device=DEV):
        self.dev = device
        random.seed(0)
        torch.manual_seed(0)
        self.base = load_folded("cpu")                         # pristine weights, cpu
        tf = make_tf(512)
        imgs = proxy_images(n_proxy)
        self.X = torch.cat([tf(i).unsqueeze(0).float() for i in imgs]).to(device)
        # teacher embeddings of the proxy set (the target of proxy_error)
        self.teacher = teacher(device)
        with torch.no_grad():
            self.T = torch.cat([self.teacher.image_encoder(self.X[i:i + 4]) for i in range(0, len(self.X), 4)])
        # Wanda ranking of the hidden channels, once, on the unpruned model
        ranker = copy.deepcopy(self.base).to(device)
        self.scores = hidden_scores(ranker, self.X[:n_rank])
        del ranker
        self.means = self._signed_means(ranker_dev=None)
        self.names = list(self.scores.keys())
        self.hidden = {n: self.scores[n].numel() for n in self.names}
        self._macs_setup()

    @torch.no_grad()
    def _signed_means(self, ranker_dev=None):
        """mean input activation (signed) of each block's point_conv, for bias compensation of pruned channels"""
        m = copy.deepcopy(self.base).to(self.dev)
        blocks = mb_blocks(m)
        acc = {}
        hooks = []
        for n, mod in blocks.items():
            def hk(md, i, o, n=n):
                a = i[0].float().mean(dim=(0, 2, 3)).cpu()
                acc[n] = a if n not in acc else acc[n] + a

            hooks.append(mod.point_conv.conv.register_forward_hook(hk))
        nb = 0
        for i in range(0, 16, 2):
            m.image_encoder(self.X[i:i + 2])
            nb += 1
        for h in hooks:
            h.remove()
        return {n: a / nb for n, a in acc.items()}

    # -----------------------------------------------------------------------
    # MAC model: MACs of a block = coef[n] x (kept hidden channels)
    # -----------------------------------------------------------------------
    def _macs_setup(self):
        m = copy.deepcopy(self.base).to("cpu")
        blocks = mb_blocks(m)
        info = {}
        hooks = []
        for n, mod in blocks.items():
            def h(md, i, o, n=n):
                info[n] = (i[0].shape[1], i[0].shape[2], o.shape[1], o.shape[2])      # cin, Hin, cout, Hout

            hooks.append(mod.register_forward_hook(h))
        with torch.no_grad():
            m.image_encoder(self.X[:1].cpu())
        for h in hooks:
            h.remove()
        self.kernel = {}
        self.coef = {}
        for n, mod in blocks.items():
            cin, hin, cout, hout = info[n]
            if isinstance(mod, MBConv):
                # inverted 1x1 (cin per channel at the input size) + depthwise k x k + point 1x1 (cout per channel)
                k = mod.depth_conv.conv.kernel_size[0]
                hw_in = (hin * hin) if True else 0
                hw_out = hout * hout
                self.coef[n] = (cin * hin * hin + k * k * hw_out + cout * hw_out)                         # MACs per kept hidden channel
            else:
                # FusedMBConv: spatial k x k conv + point 1x1
                k = mod.spatial_conv.conv.kernel_size[0]
                hw_out = hout * hout
                self.coef[n] = (cin * k * k * hw_out + cout * hw_out)
        self.total_macs = None
        m_all = self.model_macs({})
        self.total_macs = m_all

    def block_macs(self, n, ratio):
        k = max(8, int(round(self.hidden[n] * (1 - ratio))))
        return self.coef[n] * k

    def model_macs(self, policy):
        """MACs of the prunable blocks + fixed rest (fixed part from torchprofile once, cached)"""
        if not hasattr(self, "_fixed"):
            try:
                from torchprofile import profile_macs

                m = copy.deepcopy(self.base).to("cpu").image_encoder.eval()
                self._full = profile_macs(m, self.X[:1].cpu())
            except Exception:
                self._full = 34.8e9
            self._fixed = self._full - sum(self.coef[n] * self.hidden[n] for n in self.names)
        return self._fixed + sum(self.block_macs(n, policy.get(n, 0.0)) for n in self.names)

    def macs_frac(self, policy):
        return self.model_macs(policy) / self.total_macs

    # -----------------------------------------------------------------------
    # Build a pruned model and score it
    # -----------------------------------------------------------------------
    def build(self, policy, compensate=True):
        m = copy.deepcopy(self.base)
        blocks = mb_blocks(m)
        for n, r in policy.items():
            if r <= 0:
                continue
            k = max(8, int(round(self.hidden[n] * (1 - r))))
            keep = torch.topk(self.scores[n], k).indices.sort().values.tolist()
            if compensate:                                   # fold the mean contribution of the removed channels into the point_conv bias
                # removed channel j contributed W[:, j] * x_j; replacing x_j by its mean keeps the output on average
                gone = torch.tensor(sorted(set(range(self.hidden[n])) - set(keep)), dtype=torch.long)
                pc = blocks[n].point_conv.conv
                pc.bias.data += (pc.weight.data[:, gone, 0, 0].float() @ self.means[n][gone]).to(pc.bias.dtype)
            prune_block(blocks[n], keep)
        return m.to(self.dev).eval()

    @torch.no_grad()
    def proxy_error(self, m):
        E = torch.cat([m.image_encoder(self.X[i:i + 4]) for i in range(0, len(self.X), 4)])
        return float((E - self.T).norm() / self.T.norm())

    def score(self, policy, compensate=True):
        return self.proxy_error(self.build(policy, compensate))


def group_policy(lab, ratios):
    """{'s1':r,...,'n':r} -> per-block policy"""
    return {n: ratios.get(group_of(n), 0.0) for n in lab.names}
