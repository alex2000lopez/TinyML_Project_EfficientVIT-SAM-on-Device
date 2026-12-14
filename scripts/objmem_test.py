"""Object-memory feasibility test for the privacy recorder (proposal section 3.6), offline on the Mac.

Fingerprint of a marked object = mean of EfficientViT-SAM's image embedding (256 x 64 x 64, after the final LayerNorm) under the
object's mask, L2-normalized. Matching = cosine similarity between the fingerprint and every embedding cell of a new frame.

Test A, re-identification (DAVIS 2017 val, multi-object video, ground-truth masks every frame):
  fingerprint from the object's first annotated frame only (worst case: no tracking, pure long-term memory); on later frames
  - presence: max similarity on frames where the object is present vs frames where it is absent (other videos, and own frames
    where it left the view) -> ROC AUC, recall at 5 % false alarms, false alarms at 95 % recall;
  - localization: does the most similar cell fall inside the object (pointing accuracy), or on another annotated object (confusion);
  - mask: IoU vs ground truth of SAM prompted with a click at that cell, against an oracle click at the object's interior.
Test B, "hide everything like this" (COCO val2017 held-out ids[100:500], images with >= 2 instances of one category):
  fingerprint from the largest instance; local maxima of the similarity map above a threshold (outside the reference) become click
  prompts; instance recall / precision at IoU >= 0.5 against the other instances of that category, swept over the threshold.

Test C, realistic memory (DAVIS): while an object is tracked its fingerprint is refreshed every 5 frames (bank of the last 10);
  after it has been lost for G = 15 / 45 frames we re-identify it from that bank (3 clicks at the top similarity peaks) and verify
  presence with the fingerprint of the returned mask. These are the reported numbers (found 72 % / 71 %, AUC 0.89 / 0.87).

Why centre the embeddings: every SAM embedding shares a large common component, so raw cosine similarities are all high. Subtracting
the frame's mean embedding ("ctr" maps) removes it and makes the similarity more object-specific.

Data: DAVIS 2017 val (~/tinyml_work/datasets/davis_dl) and COCO val2017; embeddings are cached in ~/tinyml_work/objmem_cache.

usage (from the project root): objmem_test.py [orig|nal85] ... (default both) -> outputs/objmem/results.json, report.md, examples_*.png
env: OUT (outputs/objmem), NSEQ (DAVIS videos), NCOCO (400), ONLY_BANK=1 (test C only), SKIP_DAVIS=1"""
import sys, os, json, glob, time
sys.path.insert(0, os.path.abspath("scripts"))
sys.path.insert(0, os.path.abspath("efficientvit"))
import numpy as np, torch, torch.nn.functional as F, cv2
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as cmask
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
from qlib import load_model

# Paths: DAVIS and the embedding cache live outside the repo; COCO paths are relative to the project root
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"
DAVIS = os.path.expanduser("~/tinyml_work/datasets/davis_dl/DAVIS")
OUT = os.environ.get("OUT", "outputs/objmem")
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.expanduser("~/tinyml_work/objmem_cache")
os.makedirs(CACHE, exist_ok=True)
STRIDE = 3
MIN_PX = 200
dev = torch.device("mps")
MODELS = {"orig": None, "nal85": os.path.expanduser("~/tinyml_work/ckpt/nal85_pd4k.pt")}

# ---------------------------------------------------------------------------
# Fingerprints and similarity maps
# ---------------------------------------------------------------------------
# The embedding is a 64 x 64 grid of 256-d cells, each covering 8 x 8 pixels of the padded 512 px frame.
def make_pred(name):
    m = load_model(dev)
    if MODELS[name]:
        m.image_encoder = torch.load(MODELS[name], map_location="cpu", weights_only=False)["encoder"].float().to(dev).eval()
    return EfficientViTSamPredictor(m)

def grid_weights(mask, scale):
    """object mask (H, W) -> fraction of each 8x8 cell of the padded 512 frame covered by the object (64 x 64)."""
    H, W = mask.shape
    h, w = int(H * scale + 0.5), int(W * scale + 0.5)
    r = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    P = np.zeros((512, 512), np.float32)
    P[:h, :w] = r
    return P.reshape(64, 8, 64, 8).mean((1, 3))

def valid_cells(H, W, scale):
    v = np.zeros((64, 64), bool)
    v[:int(np.ceil(H * scale / 8)), :int(np.ceil(W * scale / 8))] = True
    return v

def cell_xy(i, j, scale):
    return ((j + 0.5) * 8 / scale, (i + 0.5) * 8 / scale)

def fingerprint(feat, wts):
    f = (feat * wts[None]).sum((1, 2)) / max(wts.sum(), 1e-6)
    return f / np.linalg.norm(f)

def simmap(feat, fp):
    return np.einsum("c,chw->hw", fp, feat) / (np.linalg.norm(feat, axis=0) + 1e-6)

def interior_point(mask):
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return float(x), float(y)

def best_mask(pred, x, y):
    ms, sc, _ = pred.predict(point_coords=np.array([[x, y]]), point_labels=np.array([1]), multimask_output=True)
    return ms[int(np.argmax(sc))]

def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0

def cover(pred_m, gt):
    return float((pred_m & gt).sum() / max(gt.sum(), 1))  # fraction of the object hidden (what matters for privacy)

def roc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    ths = np.unique(np.concatenate([pos, neg]))[::-1]
    tpr = np.array([(pos >= t).mean() for t in ths])
    fpr = np.array([(neg >= t).mean() for t in ths])
    auc = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(np.concatenate([[0], tpr, [1]]), np.concatenate([[0], fpr, [1]])))
    r_at5 = float(tpr[fpr <= 0.05].max()) if (fpr <= 0.05).any() else 0.0
    fa_at95 = float(fpr[tpr >= 0.95].min()) if (tpr >= 0.95).any() else 1.0
    return auc, r_at5, fa_at95

# ---------------------------------------------------------------------------
# Test A: DAVIS re-identification from the first frame only
# ---------------------------------------------------------------------------
def center(feat, val):
    """subtract the frame's mean embedding (over valid cells): removes the component shared by all SAM embeddings."""
    return feat - feat[:, val].mean(1)[:, None, None]

def region_box(sm, i, j, scale, H, W):
    """box prompt from the high-similarity region around the peak: cells above median + 0.6 (max - median), connected to the peak."""
    v = sm[sm > -1]
    thr = np.median(v) + 0.6 * (sm[i, j] - np.median(v))
    n, lab = cv2.connectedComponents((sm >= thr).astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(lab == lab[i, j])
    return np.array([max(xs.min() * 8 / scale, 0), max(ys.min() * 8 / scale, 0), min((xs.max() + 1) * 8 / scale, W - 1), min((ys.max() + 1) * 8 / scale, H - 1)])

def cascade_mask(pred, x, y):
    """PerSAM-style refinement: click -> best mask -> its bounding box -> click + box -> final mask."""
    m = best_mask(pred, x, y)
    if m.sum() == 0:
        return m
    ys, xs = np.nonzero(m)
    ms, _, _ = pred.predict(point_coords=np.array([[x, y]]), point_labels=np.array([1]), box=np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)[None], multimask_output=False)
    return ms[0]

def multi_click_mask(pred, sm, scale, k=3):
    """top-k similarity peaks (3x3 non-maximum suppression, within the peak's high-similarity region) as positive clicks."""
    t = torch.from_numpy(sm)[None, None]
    pk = (F.max_pool2d(t, 3, 1, 1)[0, 0].numpy() == sm)
    v = sm[sm > -1]
    i0, j0 = np.unravel_index(sm.argmax(), sm.shape)
    thr = np.median(v) + 0.6 * (sm[i0, j0] - np.median(v))
    n, lab = cv2.connectedComponents((sm >= thr).astype(np.uint8), connectivity=8)
    reg = lab == lab[i0, j0]
    c = sorted([(sm[i, j], i, j) for i, j in zip(*np.nonzero(pk & reg))], reverse=True)[:k]
    pts = np.array([cell_xy(i, j, scale) for _, i, j in c])
    ms, sc, _ = pred.predict(point_coords=pts, point_labels=np.ones(len(pts)), multimask_output=True)
    return ms[int(np.argmax(sc))]

def box_mask(pred, box):
    ms, _, _ = pred.predict(box=box[None], multimask_output=False)
    return ms[0]

def test_davis(name, pred, examples):
    seqs = open(f"{DAVIS}/ImageSets/2017/val.txt").read().split()[:int(os.environ.get("NSEQ", 999))]
    data = {}
    for s in seqs:
        fr = sorted(glob.glob(f"{DAVIS}/JPEGImages/480p/{s}/*.jpg"))
        data[s] = [(os.path.basename(f)[:-4], f, f.replace("JPEGImages", "Annotations").replace(".jpg", ".png")) for f in fr]
    feats = {}
    def get(s, k):
        key = (s, k)
        if key not in feats:
            stem, fj, _ = data[s][k]
            p = f"{CACHE}/{name}_davis_{s}_{stem}.npy"
            if os.path.exists(p):
                feats[key] = np.load(p).astype(np.float32)
            else:
                pred.set_image(np.array(Image.open(fj).convert("RGB")))
                f = pred.features[0].float().cpu().numpy()
                np.save(p, f.astype(np.float16))
                feats[key] = f
        return feats[key]
    def set_img(s, k):
        img = np.array(Image.open(data[s][k][1]).convert("RGB"))
        pred.set_image(img)
        return img
    MAPS = ("raw", "ctr")
    recs = []
    negs_other = {m: [] for m in MAPS}
    negs_self = {m: [] for m in MAPS}
    fpdb = {}
    for si, s in enumerate(seqs):
        ann0 = np.array(Image.open(data[s][0][2]))
        H, W = ann0.shape
        scale = 512 / max(H, W)
        val = valid_cells(H, W, scale)
        f0 = get(s, 0)
        f0c = center(f0, val)
        fps = {}
        for o in [int(o) for o in np.unique(ann0) if o not in (0, 255)]:
            m0 = ann0 == o
            if m0.sum() < MIN_PX:
                continue
            w = grid_weights(m0, scale)
            fps[o] = dict(raw=fingerprint(f0, w), ctr=fingerprint(f0c, w))
        fpdb[s] = fps
        for k in range(STRIDE, len(data[s]), STRIDE):
            ann = np.array(Image.open(data[s][k][2]))
            f = get(s, k)
            fc = center(f, val)
            img = None
            for o, fp in fps.items():
                gt = ann == o
                sms = {}
                for m in MAPS:
                    sm = simmap(f if m == "raw" else fc, fp[m])
                    sm[~val] = -1
                    sms[m] = sm
                if gt.sum() == 0:
                    for m in MAPS:
                        negs_self[m].append(float(sms[m].max()))
                    continue
                if gt.sum() < MIN_PX:
                    continue
                if img is None:
                    img = set_img(s, k)
                r = dict(seq=s, obj=o, k=k)
                ox, oy = interior_point(gt)
                r["iou_oracle_click"] = iou(best_mask(pred, ox, oy), gt)
                ys, xs = np.nonzero(gt)
                r["iou_oracle_box"] = iou(box_mask(pred, np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)), gt)
                for m in MAPS:
                    sm = sms[m]
                    i, j = np.unravel_index(sm.argmax(), sm.shape)
                    x, y = cell_xy(i, j, scale)
                    xi, yi = min(int(x), W - 1), min(int(y), H - 1)
                    lab = int(ann[yi, xi])
                    mc = best_mask(pred, x, y)
                    mb = cascade_mask(pred, x, y)
                    mk = multi_click_mask(pred, sm, scale)
                    r.update({f"{m}_smax": float(sm.max()), f"{m}_hit": lab == o, f"{m}_other": lab not in (0, o, 255), f"{m}_iou_click": iou(mc, gt), f"{m}_iou_box": iou(mb, gt), f"{m}_iou_multi": iou(mk, gt), f"{m}_cover_multi": cover(mk, gt), f"{m}_cover_click": cover(mc, gt)})
                    if m == "ctr" and len(examples) < 8 and k >= 30 and k % 15 == 0 and (len(examples) % 2 == 0) == (lab == o):
                        examples.append(dict(img=img.copy(), sm=sm.copy(), gt=gt, mm=mb, xy=(x, y), title=f"{s} obj{o} frame {k}: IoU {iou(mb, gt):.2f} (click + refine)", scale=scale))
                recs.append(r)
        print(f"[{name}] {si + 1}/{len(seqs)} {s}: {len(fps)} objects", flush=True)
    for si, s in enumerate(seqs):                      # absent: every 10th frame of 6 other videos, for every fingerprint
        others = [seqs[(si + d) % len(seqs)] for d in (3, 7, 11, 13, 17, 23) if seqs[(si + d) % len(seqs)] != s]
        for t in others:
            a0 = np.array(Image.open(data[t][0][2]))
            Ht, Wt = a0.shape
            vt = valid_cells(Ht, Wt, 512 / max(Ht, Wt))
            for k in range(0, len(data[t]), 10):
                ft = get(t, k)
                ftc = center(ft, vt)
                for o, fp in fpdb[s].items():
                    for m in MAPS:
                        sm = simmap(ft if m == "raw" else ftc, fp[m])
                        sm[~vt] = -1
                        negs_other[m].append(float(sm.max()))
    out = dict(n_present=len(recs), n_absent_other=len(negs_other["raw"]), n_absent_self=len(negs_self["raw"]),
               miou_oracle_click=float(np.mean([r["iou_oracle_click"] for r in recs])), miou_oracle_box=float(np.mean([r["iou_oracle_box"] for r in recs])))
    multi_seqs = {s for s in seqs if len(fpdb[s]) > 1}
    for m in MAPS:
        pos = [r[f"{m}_smax"] for r in recs]
        ao, r5o, f95o = roc(pos, negs_other[m])
        aS = roc(pos, negs_self[m]) if len(negs_self[m]) > 10 else (None, None, None)
        out[m] = dict(point_acc=float(np.mean([r[f"{m}_hit"] for r in recs])), point_on_other_object=float(np.mean([r[f"{m}_other"] for r in recs])),
                      point_acc_multiobject_videos=float(np.mean([r[f"{m}_hit"] for r in recs if r["seq"] in multi_seqs] or [np.nan])),
                      miou_memory_click=float(np.mean([r[f"{m}_iou_click"] for r in recs])), miou_memory_refined=float(np.mean([r[f"{m}_iou_box"] for r in recs])), miou_memory_3clicks=float(np.mean([r[f"{m}_iou_multi"] for r in recs])), coverage_3clicks=float(np.mean([r[f"{m}_cover_multi"] for r in recs])), coverage_click=float(np.mean([r[f"{m}_cover_click"] for r in recs])), frac_cover90_3clicks=float(np.mean([r[f"{m}_cover_multi"] >= 0.9 for r in recs])),
                      frac_iou50_refined=float(np.mean([r[f"{m}_iou_box"] >= 0.5 for r in recs])),
                      presence_vs_other_videos=dict(auc=ao, recall_at_5pct_false_alarms=r5o, false_alarms_at_95pct_recall=f95o),
                      presence_vs_own_absent_frames=dict(zip(("auc", "recall_at_5pct_false_alarms", "false_alarms_at_95pct_recall"), aS)),
                      sim_present_median=float(np.median(pos)), sim_absent_other_median=float(np.median(negs_other[m])),
                      by_frame_gap={f"{a}-{b}": dict(n=sum(1 for r in recs if a <= r["k"] < b), point_acc=float(np.mean([r[f"{m}_hit"] for r in recs if a <= r["k"] < b] or [np.nan])),
                                    miou_refined=float(np.mean([r[f"{m}_iou_box"] for r in recs if a <= r["k"] < b] or [np.nan]))) for a, b in ((0, 30), (30, 60), (60, 1000))})
    return out

# ---------------------------------------------------------------------------
# Test C: realistic memory (DAVIS), fingerprint bank refreshed while tracked
# ---------------------------------------------------------------------------
def test_davis_bank(name, pred, gaps=(15, 45)):
    """What the app would do: while the object is tracked, its fingerprint is refreshed every 5 frames (memory bank of the last 10);
    after it is lost for G frames, re-identify it from that bank. Candidate = 3 clicks at the top similarity peaks; presence is
    verified with the fingerprint of the mask SAM returns (mask-level score) instead of a single grid cell."""
    seqs = open(f"{DAVIS}/ImageSets/2017/val.txt").read().split()[:int(os.environ.get("NSEQ", 999))]
    data = {s: sorted(glob.glob(f"{DAVIS}/JPEGImages/480p/{s}/*.jpg")) for s in seqs}
    ann = lambda s, k: np.array(Image.open(data[s][k].replace("JPEGImages", "Annotations").replace(".jpg", ".png")))
    cache = {}
    def frame(s, k):
        if (s, k) not in cache:
            img = np.array(Image.open(data[s][k]).convert("RGB"))
            pred.set_image(img)
            f = pred.features[0].float().cpu().numpy()
            H, W = img.shape[:2]
            sc = 512 / max(H, W)
            v = valid_cells(H, W, sc)
            cache[(s, k)] = (f, center(f, v), v, sc, H, W)
        pred.set_image(np.array(Image.open(data[s][k]).convert("RGB")))
        return cache[(s, k)]
    def candidate(bank, s, k):
        f, fc, v, sc, H, W = frame(s, k)
        B = np.stack(bank)
        sm = np.max(np.einsum("bc,chw->bhw", B, fc), 0) / (np.linalg.norm(fc, axis=0) + 1e-6)
        sm[~v] = -1
        mk = multi_click_mask(pred, sm, sc)
        w = grid_weights(mk, sc)
        ver = float(np.max(B @ fingerprint(fc, w))) if w.sum() > 0.5 else -1.0
        i, j = np.unravel_index(sm.argmax(), sm.shape)
        return mk, float(sm.max()), ver, cell_xy(i, j, sc)
    res = {}
    for G in gaps:
        recs = []
        neg_peak = []
        neg_ver = []
        banks_end = []
        for si, s in enumerate(seqs):
            a0 = ann(s, 0)
            objs = [int(o) for o in np.unique(a0) if o not in (0, 255) and (a0 == o).sum() >= MIN_PX]
            for o in objs:
                bank_at = {}                                   # frame index -> fingerprint (refreshed every 5 frames while visible)
                for j in range(0, len(data[s]), 5):
                    m = ann(s, j) == o
                    if m.sum() >= MIN_PX:
                        f, fc, v, sc, H, W = frame(s, j)
                        bank_at[j] = fingerprint(fc, grid_weights(m, sc))
                for k in range(G, len(data[s]), 6):
                    gt = ann(s, k) == o
                    if gt.sum() < MIN_PX:
                        continue
                    bank = [bank_at[j] for j in sorted(bank_at) if j <= k - G][-10:]
                    if not bank:
                        continue
                    mk, pk, ver, (x, y) = candidate(bank, s, k)
                    f, fc, v, sc, H, W = cache[(s, k)]
                    lab = int(ann(s, k)[min(int(y), H - 1), min(int(x), W - 1)])
                    recs.append(dict(hit=lab == o, iou=iou(mk, gt), cov=cover(mk, gt), peak=pk, ver=ver))
                banks_end.append((s, [bank_at[j] for j in sorted(bank_at)][-10:]))
            print(f"[{name}] bank G={G} {si + 1}/{len(seqs)}", flush=True)
        for bi, (s, bank) in enumerate(banks_end):        # absent: 4 frames from each of 3 other videos
            if not bank:
                continue
            si = seqs.index(s)
            for d in (5, 11, 19):
                t = seqs[(si + d) % len(seqs)]
                for k in range(0, len(data[t]), max(len(data[t]) // 4, 1))[:4]:
                    mk, pk, ver, _ = candidate(bank, t, k)
                    neg_peak.append(pk)
                    neg_ver.append(ver)
        out = dict(n_present=len(recs), n_absent=len(neg_peak), point_acc=float(np.mean([r["hit"] for r in recs])),
                   miou=float(np.mean([r["iou"] for r in recs])), coverage=float(np.mean([r["cov"] for r in recs])),
                   frac_cover90=float(np.mean([r["cov"] >= 0.9 for r in recs])))
        for key, neg in (("peak", neg_peak), ("ver", neg_ver)):
            a, r5, f95 = roc([r[key] for r in recs], neg)
            out[f"presence_{key}"] = dict(auc=a, recall_at_5pct_false_alarms=r5, false_alarms_at_95pct_recall=f95)
        res[f"lost_{G}_frames"] = out
    return res

# ---------------------------------------------------------------------------
# Test B: COCO one-shot "hide everything like this"
# ---------------------------------------------------------------------------
def test_coco(name, pred, examples):
    coco = COCO(COCO_ANNOTATIONS)
    ids = json.load(open(SUBSET_IDS))[100:100 + int(os.environ.get("NCOCO", 400))]
    THS = [0.5, 0.6, 0.7, 0.8, 0.9]
    tot = {t: dict(tp_inst=0, n_inst=0, tp_pred=0, n_pred=0) for t in THS}
    cases = 0
    percat = {}
    for n_img, iid in enumerate(ids):
        info = coco.imgs[iid]
        H, W = info["height"], info["width"]
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)) if a["area"] >= 0.005 * H * W]
        bycat = {}
        for a in anns:
            bycat.setdefault(a["category_id"], []).append(a)
        groups = [g for g in bycat.values() if len(g) >= 2]
        if not groups:
            continue
        img = np.array(Image.open(f"{COCO_IMAGES}/{info['file_name']}").convert("RGB"))
        pred.set_image(img)
        f = pred.features[0].float().cpu().numpy()
        scale = 512 / max(H, W)
        val = valid_cells(H, W, scale)
        allm = {a["id"]: coco.annToMask(a).astype(bool) for a in anns}
        for g in groups:
            g = sorted(g, key=lambda a: -a["area"])
            ref = g[0]
            targets = [allm[a["id"]] for a in g[1:]]
            cases += 1
            wr = grid_weights(allm[ref["id"]], scale)
            sm = simmap(f, fingerprint(f, wr))
            sm[~val] = -1
            sm[wr > 0.3] = -1
            t = torch.from_numpy(sm)[None, None]
            peak = (F.max_pool2d(t, 5, 1, 2)[0, 0].numpy() == sm) & (sm >= min(THS))
            cand = sorted([(float(sm[i, j]), i, j) for i, j in zip(*np.nonzero(peak))], reverse=True)[:12]
            preds = []
            for s_, i, j in cand:
                x, y = cell_xy(i, j, scale)
                mm = best_mask(pred, x, y)
                if (mm & allm[ref["id"]]).sum() > 0.5 * mm.sum():
                    continue  # landed back on the reference
                if any(iou(mm, p) > 0.5 for _, p in preds):
                    continue
                preds.append((s_, mm))
            for th in THS:
                P = [m for s_, m in preds if s_ >= th]
                tot[th]["n_inst"] += len(targets)
                tot[th]["tp_inst"] += sum(any(iou(m, tg) >= 0.5 for m in P) for tg in targets)
                tot[th]["n_pred"] += len(P)
                tot[th]["tp_pred"] += sum(any(iou(m, tg) >= 0.5 for tg in targets) for m in P)
            c = coco.cats[ref["category_id"]]["name"]
            pc = percat.setdefault(c, [0, 0])
            P7 = [m for s_, m in preds if s_ >= 0.7]
            pc[0] += sum(any(iou(m, tg) >= 0.5 for m in P7) for tg in targets)
            pc[1] += len(targets)
            if len(examples) < 6 and len(targets) >= 2 and n_img % 7 == 0:
                examples.append(dict(img=img.copy(), sm=sm.copy(), ref=allm[ref["id"]], preds=[m for s_, m in preds if s_ >= 0.7], title=f"{c}: {len(targets)} other instances", scale=scale))
        if n_img % 50 == 0:
            print(f"[{name}] coco {n_img}/{len(ids)}", flush=True)
    sweep = {str(t): dict(instance_recall=v["tp_inst"] / max(v["n_inst"], 1), precision=v["tp_pred"] / max(v["n_pred"], 1), preds_per_case=v["n_pred"] / max(cases, 1)) for t, v in tot.items()}
    top = sorted(percat.items(), key=lambda kv: -kv[1][1])[:8]
    return dict(cases=cases, target_instances=tot[THS[0]]["n_inst"], sweep=sweep, recall_by_category_at_0_7={k: dict(recall=v[0] / v[1], n=v[1]) for k, v in top})

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def overlay(ax, img, mask, color, alpha=0.5):
    ax.imshow(img)
    c = np.zeros((*mask.shape, 4))
    c[mask] = (*color, alpha)
    ax.imshow(c)

def fig_examples(name, dex, cex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for tag, ex in (("davis", dex), ("coco", cex)):
        if not ex:
            continue
        fig, axs = plt.subplots(len(ex), 2, figsize=(9, 3.3 * len(ex)))
        axs = np.atleast_2d(axs)
        for r, e in enumerate(ex):
            H, W = e["img"].shape[:2]
            h, w = int(H * e["scale"] / 8 + 0.999), int(W * e["scale"] / 8 + 0.999)
            sm = cv2.resize(np.clip(e["sm"][:h, :w], 0, 1), (W, H), interpolation=cv2.INTER_NEAREST)
            axs[r, 0].imshow(e["img"])
            axs[r, 0].imshow(sm, cmap="magma", alpha=0.55, vmin=0, vmax=1)
            axs[r, 0].set_title("similarity to the stored fingerprint", fontsize=9)
            if tag == "davis":
                overlay(axs[r, 1], e["img"], e["gt"], (0.1, 0.8, 0.2), 0.35)
                c = np.zeros((H, W, 4))
                c[e["mm"]] = (0.9, 0.2, 0.2, 0.45)
                axs[r, 1].imshow(c)
                axs[r, 1].plot(*e["xy"], "w*", ms=14, mec="k")
            else:
                overlay(axs[r, 1], e["img"], e["ref"], (0.1, 0.4, 0.9), 0.5)
                for m in e["preds"]:
                    c = np.zeros((H, W, 4))
                    c[m] = (0.9, 0.2, 0.2, 0.45)
                    axs[r, 1].imshow(c)
            axs[r, 1].set_title(e["title"], fontsize=9)
            for a in axs[r]:
                a.axis("off")
        fig.suptitle({"davis": f"Re-identification ({name}): green = ground truth, red = SAM mask from the memory click (star)",
                      "coco": f"Hide everything like this ({name}): blue = marked example, red = found instances (sim >= 0.7)"}[tag], fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{OUT}/examples_{tag}_{name}.png", dpi=110)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Main: run the tests for each model and merge into results.json
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    names = sys.argv[1:] or ["orig", "nal85"]
    res = json.load(open(f"{OUT}/results.json")) if os.path.exists(f"{OUT}/results.json") else {}
    for name in names:
        t0 = time.time()
        pred = make_pred(name)
        dex, cex = [], []
        with torch.no_grad():
            res.setdefault(name, {})
            if os.environ.get("ONLY_BANK"):
                res[name]["davis_bank"] = test_davis_bank(name, pred)
            else:
                res[name].update(davis=None if os.environ.get("SKIP_DAVIS") else test_davis(name, pred, dex), coco=test_coco(name, pred, cex))
        res[name]["minutes"] = round((time.time() - t0) / 60, 1)
        fig_examples(name, dex, cex)
        json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
        print(json.dumps(res[name], indent=1))
