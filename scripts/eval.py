"""COCO mask evaluation of an EfficientViT-SAM model with prompts derived from the ground truth.

This is the metric behind every COCO number in the project (box / click best-of-3 / click centre /
click random mIoU). Other scripts import it (`import eval as E`) and call E.run + E.summarize;
run as a script it evaluates a full model and appends to results.csv (step 2, the fp32 baseline).

Prompts per object (non-crowd instances with at least 16 mask pixels):
  - box             : the GT box, one mask
  - pt_center       : one click at the mask's most interior point (max of the distance transform)
  - pt_random       : one click at a seeded random point inside the mask
  - pt_center_multi : the centre click with multimask output, keeping the mask with the best
                      predicted score ("best-of-3" in the tables)
Reports mIoU overall and by COCO size bucket (S < 32^2, M < 96^2, L otherwise). It also probes
clicks on background (no GT object) and reports how often the model returns a mask it is confident
in, an exploratory false-positive indicator.

NOTE: published numbers use ViTDet boxes (COCO mAP) or GT prompts on the full val set; ours is a
500-image subset with GT prompts, so compare to the paper's Table 2/3 only qualitatively.
The project tables use the 400 held-out images ids[100:500] of data/coco/subset_ids.json.

usage (from the project root):
    python scripts/eval.py [--model efficientvit-sam-l0] [--ckpt path] [--device mps] [--limit N] [--tag fp32_baseline] [--csv results.csv]
"""
import sys, json, time, csv, os, argparse

sys.path.insert(0, "efficientvit")
import numpy as np, torch, cv2
from pycocotools.coco import COCO
from efficientvit.sam_model_zoo import create_efficientvit_sam_model
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

# Paths (relative to the project root)
_COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
_SUBSET_IDS = "data/coco/subset_ids.json"
_COCO_IMAGES = "data/coco/val2017"
_CHECKPOINT_DIR = "efficientvit/assets/checkpoints/efficientvit_sam"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def bucket(area):
    return "S" if area < 32 ** 2 else ("M" if area < 96 ** 2 else "L")


def interior_point(m):
    """The pixel farthest from the mask border (a deterministic 'centre' click that is always inside the object)."""
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return [x, y]


def sync(dev):
    """Wait for queued GPU work so wall-clock timings are real (MPS/CUDA kernels run asynchronously)."""
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------
def run(predictor, coco, ids, root, rng, limit=None, conf_thr=0.8):
    """Returns per-prompt lists of (size bucket, IoU), background-click stats and encoder / decoder times."""
    rec = {k: [] for k in ["box", "pt_center", "pt_random", "pt_center_multi"]}
    bg_conf, bg_area, bg_n = 0, [], 0
    t_enc, t_dec = [], []
    for n, iid in enumerate(ids[:limit]):
        info = coco.imgs[iid]
        img = cv2.cvtColor(cv2.imread(f"{root}/{info['file_name']}"), cv2.COLOR_BGR2RGB)
        dev = next(predictor.model.parameters()).device
        # encoder (one call per image)
        sync(dev)
        t = time.perf_counter()
        predictor.set_image(img)
        sync(dev)
        t_enc.append(time.perf_counter() - t)
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid))
        union = np.zeros(img.shape[:2], bool)
        for a in anns:
            union |= coco.annToMask(a).astype(bool)
        # decoder: 4 prompt types per object
        for a in anns:
            if a.get("iscrowd", 0):
                continue
            gt = coco.annToMask(a).astype(bool)
            area = int(gt.sum())
            if area < 16:
                continue
            b = bucket(a["area"])
            x, y, w, h = a["bbox"]
            lab = np.array([1], dtype=np.int32)
            sync(dev)
            t = time.perf_counter()
            m, _, _ = predictor.predict(box=np.array([x, y, x + w, y + h], dtype=np.float32), multimask_output=False)
            sync(dev)
            t_dec.append(time.perf_counter() - t)
            rec["box"].append((b, iou(m[0], gt)))
            c = np.array([interior_point(gt)], dtype=np.float32)
            m, _, _ = predictor.predict(point_coords=c, point_labels=lab, multimask_output=False)
            rec["pt_center"].append((b, iou(m[0], gt)))
            ys, xs = np.nonzero(gt)
            k = rng.integers(len(ys))
            r = np.array([[xs[k], ys[k]]], dtype=np.float32)
            m, _, _ = predictor.predict(point_coords=r, point_labels=lab, multimask_output=False)
            rec["pt_random"].append((b, iou(m[0], gt)))
            # best-of-3: multimask output, keep the mask with the highest predicted IoU score
            m, s, _ = predictor.predict(point_coords=c, point_labels=lab, multimask_output=True)
            rec["pt_center_multi"].append((b, iou(m[int(np.argmax(s))], gt)))
        # 2 clicks on background (at least 7 px away from every object)
        free = np.argwhere(~cv2.dilate(union.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool))
        if len(free):
            for _ in range(2):
                y, x = free[rng.integers(len(free))]
                m, s, _ = predictor.predict(point_coords=np.array([[x, y]], dtype=np.float32), point_labels=np.array([1], dtype=np.int32), multimask_output=True)
                j = int(np.argmax(s))
                bg_n += 1
                bg_conf += int(s[j] >= conf_thr)
                bg_area.append(float(m[j].mean()))
        if n % 50 == 0:
            print(f"{n}/{len(ids[:limit])}", flush=True)
    return rec, dict(bg_n=bg_n, bg_conf=bg_conf, bg_area=bg_area), t_enc, t_dec


def summarize(rec):
    """mIoU (in %) per prompt type, overall and per size bucket."""
    out = {}
    for k, v in rec.items():
        a = np.array([x[1] for x in v])
        row = {"n": len(a), "mIoU": 100 * a.mean()}
        for bk in "SML":
            s = [x[1] for x in v if x[0] == bk]
            row["mIoU_" + bk] = 100 * np.mean(s) if s else float("nan")
        out[k] = row
    return out


# ---------------------------------------------------------------------------
# Command line: evaluate a full model and append to the CSV
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientvit-sam-l0")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="fp32_baseline")
    ap.add_argument("--csv", default="results.csv")
    a = ap.parse_args()
    ckpt = a.ckpt or f"{_CHECKPOINT_DIR}/{a.model.replace('-', '_')}.pt"
    dev = torch.device(a.device)
    model = create_efficientvit_sam_model(a.model, pretrained=True, weight_url=ckpt).to(dev).eval()
    coco = COCO(_COCO_ANNOTATIONS)
    ids = json.load(open(_SUBSET_IDS))
    with torch.no_grad():
        rec, bg, te, td = run(EfficientViTSamPredictor(model), coco, ids, _COCO_IMAGES, np.random.default_rng(0), a.limit)
    S = summarize(rec)
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["tag", "model", "device", "prompt", "n", "mIoU", "mIoU_S", "mIoU_M", "mIoU_L", "bg_clicks", "bg_conf_rate", "enc_ms_median", "dec_ms_median"])
        for k, r in S.items():
            w.writerow([a.tag, a.model, a.device, k, r["n"], f"{r['mIoU']:.2f}", f"{r['mIoU_S']:.2f}", f"{r['mIoU_M']:.2f}", f"{r['mIoU_L']:.2f}",
                        bg["bg_n"], f"{bg['bg_conf'] / max(bg['bg_n'], 1):.3f}", f"{np.median(te) * 1e3:.1f}", f"{np.median(td) * 1e3:.1f}"])
    for k, r in S.items():
        print(k, {kk: round(vv, 2) for kk, vv in r.items()})
    print("background clicks:", bg["bg_n"], "confident-mask rate (pred IoU>=0.8):", round(bg["bg_conf"] / max(bg["bg_n"], 1), 3), "mean mask area frac:", round(float(np.mean(bg["bg_area"])), 3))
