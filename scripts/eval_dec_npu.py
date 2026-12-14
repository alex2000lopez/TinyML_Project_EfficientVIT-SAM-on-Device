"""Mask quality of a decoder ONNX run on the phone NPU vs the same ONNX in fp32 on the Mac, with COCO GT prompts.

Same prompt protocol as eval.py (GT box, interior click single + best-of-3, seeded random click) on
held-out images. Two modes:
  prep  : computes the image embeddings (Mac, fp32) and the sparse prompt embeddings (the app also
          computes these on the CPU), runs the fp32 decoder for the reference outputs and writes
          everything to ~/tinyml_work/decnpu/ (emb.f32, sparse.f32, idx.i32, meta.json, ref.npz).
          These files are pushed to the phone and run with our phone batch decoder (not included).
  score : reads the phone's fp16 outputs, upsamples the low-res masks to the image size (SAM
          postprocess) and reports mIoU vs GT for NPU and fp32, plus the NPU-vs-fp32 mask agreement.
Night-3 result (1119 prompts): NPU = fp32 (box 77.08 / 77.08, best-of-3 51.78 / 51.78, agreement 99.67 %).

usage (from the project root):
    python scripts/eval_dec_npu.py prep N dec.onnx
    python scripts/eval_dec_npu.py score out.f16 label     (appends to outputs/night3_results.jsonl)
env: ENC=ckpt.pt uses a pruned encoder checkpoint for the embeddings (default: original L0)
"""
import sys, os, json

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
import numpy as np, torch, onnxruntime as ort, torch.nn.functional as F
from pycocotools.coco import COCO
import eval as E
from modlib import *

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"
RESULTS_JSONL = "outputs/night3_results.jsonl"

W = os.path.expanduser("~/tinyml_work/decnpu")   # decoder test data (shared with gptq_dec.py)
os.makedirs(W, exist_ok=True)
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:]
m = load_folded("cpu").eval()
if os.environ.get("ENC"):
    m.image_encoder = torch.load(os.environ["ENC"], weights_only=False)["encoder"]
m.transform = make_tf(512)
L = m.image_size[0]


def post(lo, isz, osz):
    """Low-res logits -> binary mask at the original image size (SAM's postprocess_masks)."""
    return (m.postprocess_masks(torch.from_numpy(lo.astype(np.float32))[None], isz, osz)[0] > 0).numpy()


if sys.argv[1] == "prep":
    # -----------------------------------------------------------------------
    # prep: embeddings, prompt embeddings and fp32 reference outputs
    # -----------------------------------------------------------------------
    N = int(sys.argv[2])
    dec = ort.InferenceSession(sys.argv[3], providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    fe = open(f"{W}/emb.f32", "wb")
    sps, idx, meta, ref = [], [], [], []
    for n, iid in enumerate(ids[:N]):
        info = coco.imgs[iid]
        img = read_rgb(f"{COCO_IMAGES}/{info['file_name']}")
        h, w = img.shape[:2]
        s = L / max(h, w)
        with torch.no_grad():
            emb = m.image_encoder(m.transform(img)[None].float())
        e = emb.numpy().astype(np.float32)
        fe.write(e.tobytes())
        isz = (int(h * s + 0.5), int(w * s + 0.5))
        for a in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
            if a.get("iscrowd", 0):
                continue
            gt = coco.annToMask(a).astype(bool)
            if gt.sum() < 16:
                continue
            x, y, bw, bh = a["bbox"]
            c = E.interior_point(gt)
            ys, xs = np.nonzero(gt)
            k = rng.integers(len(ys))
            for kind, pr in (("box", None), ("center", c), ("random", [xs[k], ys[k]])):
                with torch.no_grad():
                    if kind == "box":
                        sp, _ = m.prompt_encoder(points=None, boxes=torch.tensor([[x * s, y * s, (x + bw) * s, (y + bh) * s]], dtype=torch.float32), masks=None)
                    else:
                        sp, _ = m.prompt_encoder(points=(torch.tensor([[[pr[0] * s, pr[1] * s]]], dtype=torch.float32), torch.ones(1, 1, dtype=torch.int64)), boxes=None, masks=None)
                sp = sp.numpy().astype(np.float32)
                assert sp.shape == (1, 2, 256)
                mk, sc = dec.run(None, {"image_embeddings": e, "sparse": sp})
                ref.append((mk[0].astype(np.float16), sc[0].astype(np.float16)))
                sps.append(sp)
                idx.append(n)
                meta.append({"img": n, "iid": iid, "ann": a["id"], "kind": kind, "isz": isz, "osz": [h, w]})
        if n % 10 == 0:
            print(n, len(meta), flush=True)
    fe.close()
    np.concatenate(sps).tofile(f"{W}/sparse.f32")
    np.array(idx, np.int32).tofile(f"{W}/idx.i32")
    json.dump(meta, open(f"{W}/meta.json", "w"))
    np.savez(f"{W}/ref.npz", mk=np.stack([r[0] for r in ref]), sc=np.stack([r[1] for r in ref]))
    print("prompts", len(meta))
else:
    # -----------------------------------------------------------------------
    # score: phone outputs (4 masks of 256x256 + 4 scores per prompt, fp16) vs GT and vs fp32
    # -----------------------------------------------------------------------
    out, label = sys.argv[2], sys.argv[3]
    meta = json.load(open(f"{W}/meta.json"))
    P = len(meta)
    ref = np.load(f"{W}/ref.npz")
    raw = np.fromfile(out, np.float16).reshape(P, -1)
    npu_mk = raw[:, :4 * 256 * 256].reshape(P, 4, 256, 256)
    npu_sc = raw[:, 4 * 256 * 256:]
    res = {k: {"npu": [], "fp32": []} for k in ("box", "pt_center", "pt_random", "pt_center_multi")}
    agree = []
    gtc = {}
    for p, mt in enumerate(meta):
        key = mt["ann"]
        if key not in gtc:
            gtc = {key: coco.annToMask(coco.anns[key]).astype(bool)}
        gt = gtc[key]
        isz, osz = tuple(mt["isz"]), tuple(mt["osz"])
        for src, mk, sc in (("npu", npu_mk[p], npu_sc[p]), ("fp32", ref["mk"][p], ref["sc"][p])):
            # mask 0 is the single-mask output; masks 1-3 are the multimask outputs (best-of-3 by score)
            m0 = post(mk[0:1], isz, osz)[0]
            if mt["kind"] == "box":
                res["box"][src].append(E.iou(m0, gt))
            elif mt["kind"] == "random":
                res["pt_random"][src].append(E.iou(m0, gt))
            else:
                res["pt_center"][src].append(E.iou(m0, gt))
                j = 1 + int(np.argmax(sc[1:4].astype(np.float32)))
                res["pt_center_multi"][src].append(E.iou(post(mk[j:j + 1], isz, osz)[0], gt))
            if src == "npu":
                a0 = m0
            else:
                agree.append(E.iou(a0, m0))
    r = {"label": label, "prompts": P, **{f"{k}_{s}": round(100 * float(np.mean(v[s])), 2) for k, v in res.items() for s in ("npu", "fp32")}, "npu_vs_fp32_mask_iou": round(100 * float(np.mean(agree)), 2)}
    open(RESULTS_JSONL, "a").write(json.dumps(r) + "\n")
    print(r)
