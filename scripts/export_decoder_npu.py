"""NPU-friendly ONNX export of the SAM mask decoder (the sparse prompt embedding is an input, computed on the CPU in the app).

History of the fix
------------------
The first QNN attempts (ORT 1.29) segfaulted while building the session. A bisection first pointed
at the rank-3 -> rank-2 Reshape + 4096-row Gemm of the image tokens, so this script can replace
every nn.Linear by a 1x1 Conv on a [1, C, N, 1] layout (mode conv) or by a rank-4 MatMul (mode
matmul4d). The real cause (night 3) was the `repeat_interleave` (ONNX Tile) at the start of SAM's
predict_masks, a no-op at batch 1. With the Tile removed (default, see Dec.forward) the plain
nn.Linear graph (mode none) works: 5.2 ms on the NPU vs ~25 ms on 4 CPU threads, masks equal to fp32.
The app's decoders have Gemm nodes and no Tile, i.e. they are mode-none exports:
  sam_decoder_npu2.onnx : 2 prompt tokens (click / box)
  sam_decoder_npu3.onnx : NPTS=3 ONE=1, tracking variant with 3 tokens and only the single-mask output
No onnxsim (it re-fuses MatMul+Add into Gemm).

usage (from the project root):
    python scripts/export_decoder_npu.py out.onnx [mode=conv|matmul4d|none]
env: NPTS (2; prompt tokens of the example input), ONE=1 (single-mask output), TILE=1 (keep the original predict_masks)
"""
import sys

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import torch, torch.nn as nn, numpy as np, warnings

warnings.filterwarnings("ignore")
from qlib import load_model

out = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "conv"
NOTILE = True   # mode 'none' keeps nn.Linear
import os

NOTILE = not os.environ.get("TILE")
ONE = bool(os.environ.get("ONE"))
m = load_model(torch.device("cpu")).eval()
m.requires_grad_(False)
pe = m.prompt_encoder
md = m.mask_decoder


# ---------------------------------------------------------------------------
# Optional nn.Linear replacements (modes conv / matmul4d)
# ---------------------------------------------------------------------------
class ConvLinear(nn.Module):
    """y = x W^T + b for x [..., N, C] computed as a 1x1 conv on [1, C, N, 1] (rank-4 throughout)"""

    def __init__(self, lin):
        super().__init__()
        self.c = nn.Conv2d(lin.in_features, lin.out_features, 1, bias=lin.bias is not None)
        self.c.weight.data = lin.weight.data[:, :, None, None].clone()
        if lin.bias is not None:
            self.c.bias.data = lin.bias.data.clone()

    def forward(self, x):
        sh = x.shape
        x4 = x.reshape(1, -1, sh[-1]).transpose(1, 2).unsqueeze(-1)           # [1, C, N, 1]
        y = self.c(x4).squeeze(-1).transpose(1, 2)                                           # [1, N, O]
        return y.reshape(*sh[:-1], y.shape[-1])


class MM4(nn.Module):
    """y = x W^T + b with x kept rank-4 [1, 1, N, C] (batched MatMul, no Gemm)"""

    def __init__(self, lin):
        super().__init__()
        self.w = nn.Parameter(lin.weight.data.t().clone()[None, None])
        self.b = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None

    def forward(self, x):
        sh = x.shape
        y = torch.matmul(x.reshape(1, 1, -1, sh[-1]), self.w)
        if self.b is not None:
            y = y + self.b
        return y.reshape(*sh[:-1], y.shape[-1])


def swap(mod):
    for n, c in mod.named_children():
        if isinstance(c, nn.Linear):
            if mode != "none":
                setattr(mod, n, ConvLinear(c) if mode == "conv" else MM4(c))
        else:
            swap(c)


# ---------------------------------------------------------------------------
# The exported decoder: (image embedding, sparse prompt embedding) -> (masks, IoU scores)
# ---------------------------------------------------------------------------
class Dec(nn.Module):
    def __init__(self, md):
        super().__init__()
        self.md = md
        # no mask prompt: the dense prompt embedding and the positional encoding are constants
        self.register_buffer("dense", pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, 64, 64).clone())
        self.register_buffer("pe", pe.get_dense_pe().clone())

    def forward(self, image_embeddings, sparse):
        if not NOTILE:
            return self.md.predict_masks(image_embeddings=image_embeddings, image_pe=self.pe, sparse_prompt_embeddings=sparse, dense_prompt_embeddings=self.dense)
        # batch-1 copy of segment_anything MaskDecoder.predict_masks without repeat_interleave / expand (the Tile op crashes QNN HTP prepare)
        md = self.md
        tokens = torch.cat((torch.cat([md.iou_token.weight, md.mask_tokens.weight], dim=0).unsqueeze(0), sparse), dim=1)
        src = image_embeddings + self.dense
        b, c, h, w = src.shape
        hs, src = md.transformer(src, self.pe, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1:(1 + md.num_mask_tokens), :]
        src = src.transpose(1, 2).reshape(b, c, h, w)
        up = md.output_upscaling(src)
        K = 1 if ONE else md.num_mask_tokens               # ONE=1: tracking variant, only the single-mask output (index 0) and its IoU score
        hyper_in = torch.stack([md.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]) for i in range(K)], dim=1)
        b, c, h, w = up.shape
        masks = (hyper_in @ up.reshape(b, c, h * w)).reshape(b, -1, h, w)
        iou = md.iou_prediction_head(iou_token_out)
        return (masks, iou[:, :1]) if ONE else (masks, iou)


# ---------------------------------------------------------------------------
# Check against the original predict_masks on a random input, then export
# ---------------------------------------------------------------------------
import copy

ref = Dec(copy.deepcopy(md)).eval()
md2 = copy.deepcopy(md)
swap(md2)
dec = Dec(md2).eval()
emb = torch.randn(1, 256, 64, 64) * 0.07
sp = torch.randn(1, int(os.environ.get("NPTS", "2")), 256) * 0.1
with torch.no_grad():
    a, b = ref(emb, sp), dec(emb, sp)
k = b[0].shape[1]
print("max |diff| masks", float((a[0][:, :k] - b[0]).abs().max()), "scores", float((a[1][:, :k] - b[1]).abs().max()))
torch.onnx.export(dec, (emb, sp), out, input_names=["image_embeddings", "sparse"], output_names=["masks", "scores"], opset_version=17, dynamo=False, do_constant_folding=True)
import onnx
from collections import Counter

g = onnx.load(out).graph
print("exported", out, len(g.node), "nodes", dict(Counter(n.op_type for n in g.node)))
