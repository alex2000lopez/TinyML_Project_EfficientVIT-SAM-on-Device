"""Privacy-leak evaluation for the SAM Live recorder (proposal 3.6): how often is a marked object visible without blur?

A leak = a frame in which a marked object is present (ground truth) but less than (1 - tau) of it is covered by the hidden region
(the union of the masks the recorder pixelates: tracked masks + held "memory" regions, thresholded at logit > -1 like the app's Redact).

Subcommands (run from project/, env tinyml_evit):
  memcheck            object-memory prompt variants and verification-score distributions on DAVIS 2017 val (the realistic-memory test of
                      outputs/objmem: fingerprint bank refreshed every 5 frames while visible, object lost for 15 frames); picks the
                      re-attach threshold -> outputs/leak_eval/memcheck.json
  sim                 offline port of the app's tracker (SamPipeline/MainActivity: tap, box+point tracking with the motion estimate, loss
                      rules) and of its object memory (ObjectMemory.kt), run on clips with ground truth, for each model config (embedding
                      source x measured per-frame period/latency) with memory off/on -> outputs/leak_eval/sim_*.json + report tables
  gt                  ground truth for a phone recording from a few keyframe clicks (fp32 SAM propagated with the same tracker)
  device              leaks of an actual on-device recording: the logged hide masks (SAMLive_*_masks.bin) against the ground truth
                      on the raw video, joined on the camera timestamps

Two output models are simulated (they differ for slow models):
  app   = what SAM Live records: only processed frames, each with the mask computed on it (a slow model gives a low frame-rate video;
          leaks come from tracking failures, which get worse when the scene moves a lot between processed frames);
  held  = a recorder that writes every camera frame and draws the latest available mask on it (stale by the model's latency).
Leak rates are time-weighted (each output frame counts for the time it is shown) over the time the object is present.
"""
import sys, os, json, glob, time, argparse
sys.path.insert(0, os.path.abspath("scripts")); sys.path.insert(0, os.path.abspath("efficientvit"))
import numpy as np, cv2

DAVIS = os.path.expanduser("~/tinyml_work/datasets/davis_dl/DAVIS")
CACHE = os.path.expanduser("~/tinyml_work/leak_cache")
OUT = "outputs/leak_eval"
os.makedirs(OUT, exist_ok=True)
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)
MIN_PX = 50          # ground-truth area (in the 512 frame) below which an object counts as absent
TAUS = (0.05, 0.25, 0.5)

# ------------------------------------------------------------------ models
_torch = {}
def torch_dev():
    import torch
    if "dev" not in _torch: _torch["dev"] = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return _torch["dev"]

def sam_model():
    """fp32 EfficientViT-SAM L0 (prompt encoder + mask decoder are always this one; the phone runs the same decoder in fp16 on the NPU)"""
    if "sam" not in _torch:
        import torch
        from qlib import load_model
        _torch["sam"] = load_model(torch_dev()).eval()
    return _torch["sam"]

def letterbox512(img):
    H, W = img.shape[:2]; s = 512 / max(H, W); w, h = min(512, round(W * s)), min(512, round(H * s))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR), w, h

class Encoder:
    """embedding source: 'torch:orig' (fp32 original), 'torch:<ckpt.pt>' (PyTorch checkpoint), 'onnx:<fused .onnx>' (the deployed NPU file,
    run with ONNX Runtime CPU on the Mac: uint8 RGBA in, LayerNorm-ed embedding out)"""
    def __init__(self, spec):
        self.spec = spec; kind, arg = spec.split(":", 1)
        self.tag = (kind + "_" + os.path.basename(arg).replace(".onnx", "").replace(".pt", "")).replace(".", "_")
        if kind == "onnx":
            import onnxruntime as ort
            self.sess = ort.InferenceSession(arg, providers=["CPUExecutionProvider"])
            self.fused = self.sess.get_inputs()[0].name == "pixels"
        else:
            import torch
            m = sam_model()
            if arg != "orig":
                self.enc = torch.load(os.path.expanduser(arg), map_location="cpu", weights_only=False)["encoder"].float().to(torch_dev()).eval()
            else: self.enc = m.image_encoder
        self.kind = kind

    def __call__(self, img, key=None):
        """img: RGB uint8 (H, W, 3) -> (embedding float32 [256,64,64], w, h of the 512 frame)"""
        small, w, h = letterbox512(img)
        p = f"{CACHE}/{self.tag}/{key}.npy" if key else None
        if p and os.path.exists(p): return np.load(p).astype(np.float32), w, h
        if self.kind == "onnx":
            x = np.zeros((1, 512, 512, 4), np.uint8); x[0, :, :, 0] = 124; x[0, :, :, 1] = 116; x[0, :, :, 2] = 104; x[0, :, :, 3] = 255
            x[0, :h, :w, :3] = small
            e = self.sess.run(None, {"pixels": x})[0][0]
        else:
            import torch
            x = np.zeros((512, 512, 3), np.float32); x[:h, :w] = (small.astype(np.float32) - MEAN) / STD
            with torch.no_grad(): e = self.enc(torch.from_numpy(x.transpose(2, 0, 1))[None].to(torch_dev()))[0].float().cpu().numpy()
        if p: os.makedirs(os.path.dirname(p), exist_ok=True); np.save(p, e.astype(np.float16))
        return e.astype(np.float32), w, h

def decode(emb_t, pts=None, box=None, pad=None, out="all"):
    """SAM decoder with explicit prompt tokens in 512-frame coordinates (the decoder frame is 2x). pad: add the padding point (SAM adds it
    whenever there is no box). Returns (logits [k,256,256], scores [k]) for all 4 outputs ('all'), or index 0 ('single')."""
    import torch
    m = sam_model(); pe = m.prompt_encoder; dev = torch_dev(); toks = []
    with torch.no_grad():
        if pts is not None and len(pts):
            c = torch.tensor(np.asarray(pts, np.float32)[None] * 2, device=dev); l = torch.ones(c.shape[:2], device=dev)
            toks.append(pe._embed_points(c, l, pad=(box is None) if pad is None else pad))
        if box is not None: toks.append(pe._embed_boxes(torch.tensor(np.asarray(box, np.float32)[None] * 2, device=dev)))
        sp = torch.cat(toks, 1)
        dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, 64, 64)
        lo, iou = m.mask_decoder.predict_masks(image_embeddings=emb_t, image_pe=pe.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=dense)
        lo = lo[0].float().cpu().numpy(); iou = iou[0].float().cpu().numpy()
    return (lo[:1], iou[:1]) if out == "single" else (lo, iou)

def up2(g, w, h):
    """256-grid boolean (mh x mw) -> the 512 frame (h, w); odd sizes: the last row/column repeats the last cell"""
    m = np.repeat(np.repeat(g, 2, 0), 2, 1)
    if m.shape[0] < h: m = np.concatenate([m, m[-1:]], 0)
    if m.shape[1] < w: m = np.concatenate([m, m[:, -1:]], 1)
    return m[:h, :w]

def to_t(emb):
    import torch
    return torch.from_numpy(emb)[None].to(torch_dev())

# ------------------------------------------------------------------ app helpers (MainActivity.kt)
def mask_box(m, mw, mh):
    v = m[:mh, :mw] > 0; n = int(v.sum())
    if n < 20: return None
    ys, xs = np.nonzero(v); return np.array([xs.min() * 2., ys.min() * 2., (xs.max() + 1) * 2., (ys.max() + 1) * 2., n])

def mask_core(m, mw, mh):
    v = m[:mh, :mw] > 0
    if not v.any(): return None
    ys, xs = np.nonzero(v); cy, cx = ys.mean(), xs.mean(); k = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
    return np.array([xs[k] * 2. + 1, ys[k] * 2. + 1])

def shift_mask(m, dx, dy, mw, mh):
    if dx == 0 and dy == 0: return
    src = m[:mh, :mw].copy(); out = np.full((mh, mw), -10., np.float32)
    ys0, ys1 = max(0, dy), min(mh, mh + dy); xs0, xs1 = max(0, dx), min(mw, mw + dx)
    if ys1 > ys0 and xs1 > xs0: out[ys0:ys1, xs0:xs1] = src[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    m[:mh, :mw] = out

class Shift:
    """estimateShift: coarse-to-fine SAD block matching on 1/6 and 1/3 scale luminance of the 512 frame, between consecutive processed frames"""
    def __init__(self): self.prev = None
    def __call__(self, small):
        h, w = small.shape[:2]; fh, fw = h // 3, w // 3; gh, gw = fh // 2, fw // 2
        fine = small[:fh * 3, :fw * 3].astype(np.int32).reshape(fh, 3, fw, 3, 3).sum((1, 3, 4)) // 27
        coarse = fine[:gh * 2, :gw * 2].reshape(gh, 2, gw, 2).sum((1, 3)) // 4
        prev = self.prev; self.prev = (fine, coarse, w, h)
        if prev is None or prev[2] != w or prev[3] != h: return np.zeros(2)
        pf, pc = prev[0], prev[1]
        def sad(cur, pr, dx, dy, m):
            ch, cw = cur.shape; return int(np.abs(cur[m:ch - m, m:cw - m] - pr[m - dy:ch - m - dy, m - dx:cw - m - dx]).sum())
        mc = 12; zero = sad(coarse, pc, 0, 0, mc); best, bx, by = zero, 0, 0
        for dy in range(-mc, mc + 1):
            for dx in range(-mc, mc + 1):
                c = sad(coarse, pc, dx, dy, mc)
                if c < best: best, bx, by = c, dx, dy
        if best >= 0.97 * zero: return np.zeros(2)
        mf = 2 * mc + 2; fb, fx, fy = None, 2 * bx, 2 * by
        for dy in range(2 * by - 2, 2 * by + 3):
            for dx in range(2 * bx - 2, 2 * bx + 3):
                c = sad(fine, pf, dx, dy, mf)
                if fb is None or c < fb: fb, fx, fy = c, dx, dy
        return np.array([fx * 3., fy * 3.])

# ------------------------------------------------------------------ object memory (ObjectMemory.kt)
def frame_mean(emb, wc, hc): return emb[:, :hc, :wc].mean((1, 2))

def cell_weights(m, mw, mh):
    v = np.zeros((256, 256), np.float32); v[:mh, :mw] = m[:mh, :mw] > 0
    w = v.reshape(64, 4, 64, 4).sum((1, 3)) / 16.; return w, float(w.sum())

def fingerprint(emb, mean, w, tot):
    if tot < 0.5: return None
    f = (emb * w[None]).sum((1, 2)) / tot - mean; n = np.linalg.norm(f)
    return f / n if n > 1e-8 else None

def best_cos(fp, bank): return float(max(float(b @ fp) for b in bank))

def sim_map(emb, mean, bank, wc, hc):
    fc = emb[:, :hc, :wc].reshape(256, -1) - mean[:, None]; nrm = np.sqrt((fc ** 2).sum(0)) + 1e-6
    sm = np.full((64, 64), -1., np.float32); sm[:hc, :wc] = ((np.stack(bank) @ fc) / nrm).max(0).reshape(hc, wc); return sm

def peaks(sm, wc, hc, k):
    vals = np.sort(sm[:hc, :wc].ravel()); med = vals[len(vals) // 2]; i0, j0 = np.unravel_index(np.argmax(sm[:hc, :wc]), (hc, wc))
    bv = sm[i0, j0]; thr = med + 0.6 * (bv - med)
    _, lab = cv2.connectedComponents((sm[:hc, :wc] >= thr).astype(np.uint8), connectivity=8); reg = np.zeros((64, 64), bool); reg[:hc, :wc] = lab == lab[i0, j0]
    padded = np.pad(sm, 1, constant_values=-1e9); mx = cv2.dilate(padded, np.ones((3, 3), np.uint8))[1:-1, 1:-1] == sm
    c = sorted([(sm[i, j], i, j) for i, j in zip(*np.nonzero(reg & mx))], reverse=True)[:k]
    return [(j * 8. + 4, i * 8. + 4) for _, i, j in c], float(bv)

def touches_border(m, mw, mh, b=2):
    v = m[:mh, :mw] > 0; return bool(v[:b].any() or v[-b:].any() or v[:, :b].any() or v[:, -b:].any())

def dilate(m, mw, mh): m[:mh, :mw] = cv2.dilate(np.ascontiguousarray(m[:mh, :mw]), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)

VARIANTS = {   # memory prompt -> (clicks, pad, which outputs); the app's options: decodePoints(tokens=3) / (tokens=2)
    "R_3clicks_pad_multi": (3, True, "multi"),       # the feasibility report's prompt (4 tokens: no such graph on the phone)
    "A3_3clicks_single": (3, False, "single"),       # 3-token NPU graph (single-mask output only)
    "A2_2clicks_multi": (2, False, "multi"),         # 2-token NPU graph, 4 outputs
    "A1_1click_pad_multi": (1, True, "multi"),       # 2-token NPU graph: 1 click + padding point
}

def memory_prompt(emb_t, pts, variant):
    n, pad, out = VARIANTS[variant]; pts = pts[:n]
    lo, sc = decode(emb_t, pts=pts, pad=pad, out="single" if out == "single" else "all")
    k = 0 if out == "single" else 1 + int(np.argmax(sc[1:4]))
    return lo[k], float(sc[k])

# ------------------------------------------------------------------ tracker (MainActivity.decodeStage), one clip, several objects
P = dict(MEM_EVERY=2, MEM_REFRESH=5, MEM_BANK=6, MEM_FP_MIN_SCORE=0.7, MEM_VER_THR=0.93, HELD_MAX=150, SEARCH_MAX=900, HELD_GROW_EVERY=3, HELD_GROW_MAX=10,
         MEM_DRIFT=0.5, MEM_PROBATION=0.9, MEM_NEG=4, variant="A2_2clicks_multi")      # = MainActivity's MEM_* constants (prompt and threshold chosen by memcheck)

class Track:
    def __init__(self, oid): self.oid = oid; self.box = None; self.area = 0.; self.frames = 0; self.ref = [0., 0.]; self.mask = np.full((256, 256), -10., np.float32); self.score = 0.; self.born = False
    bank = None; since = 0; held = False; age = 0; visible = True; neg = None; probation = False; backup = None

class AppSim:
    def __init__(self, memory, params=P, log=None):
        self.mem = memory; self.p = dict(params); self.tracks = []; self.shift = Shift(); self.log = log if log is not None else []

    def next_box(self, tr, bb, w, h):
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]; cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        if tr.frames == 1 or tr.ref[0] == 0:
            if tr.frames >= 1: tr.ref = [bw, bh]
        if tr.ref[0] > 0: bw = min(bw, tr.ref[0] * 1.15); bh = min(bh, tr.ref[1] * 1.15)
        px, py = 0.03 * bw + 4, 0.03 * bh + 4
        tr.box = np.array([max(cx - bw / 2 - px, 0), max(cy - bh / 2 - py, 0), min(cx + bw / 2 + px, w), min(cy + bh / 2 + py, h)])

    def tap(self, emb_t, oid, x, y, w, h, gt=None):
        """the app's tap rule; with [gt] (simulated user who taps again until the mask is right) the multimask output closest to it"""
        mw, mh = w // 2, h // 2; lo, sc = decode(emb_t, pts=[(x, y)])
        best_s = sc[1:4].max(); best, chosen = -1, -1
        for k in (1, 2, 3):
            big = (lo[k][:mh, :mw] > 0).sum() > 0.4 * mw * mh
            if sc[k] >= 0.8 * best_s and not big and sc[k] > chosen: chosen, best = sc[k], k
        if best < 0: best = 1 + int(np.argmax(sc[1:4]))
        if gt is not None:
            def iou(k):
                hm = up2(lo[k][:mh, :mw] > 0, w, h); u = (hm | gt).sum(); return (hm & gt).sum() / u if u else 0
            best = max((1, 2, 3), key=iou)
        tr = Track(oid); tr.born = True; tr.score = float(sc[best]); tr.mask = lo[best].copy(); bb = mask_box(tr.mask, mw, mh)
        if bb is None: return None
        tr.area = bb[4]; tr.bank = []; self.next_box(tr, bb, w, h); self.tracks = [t for t in self.tracks if t.oid != oid] + [tr]; return tr

    def step(self, emb, emb_t, small, w, h, taps=()):
        """one processed frame: taps [(oid, x, y)] in the 512 frame, then tracking, memory; returns the hidden region (h, w) bool"""
        p = self.p; mw, mh = w // 2, h // 2; shift = self.shift(small)
        for t in self.tracks: t.born = False
        for oid, x, y, g in taps: self.tap(emb_t, oid, x, y, w, h, g)
        jobs = []
        for tr in list(self.tracks):
            if tr.born or tr.held or tr.box is None: continue
            core = mask_core(tr.mask, mw, mh)
            if core is None: self.tracks.remove(tr); continue
            b = tr.box; sb = np.array([np.clip(b[0] + shift[0], 0, w - 8), np.clip(b[1] + shift[1], 0, h - 8), np.clip(b[2] + shift[0], 8, w), np.clip(b[3] + shift[1], 8, h)])
            pt = (np.clip(core[0] + shift[0], sb[0], sb[2]), np.clip(core[1] + shift[1], sb[1], sb[3]))
            jobs.append((tr, sb, pt))
        dx, dy = int(round(shift[0] / 2)), int(round(shift[1] / 2))
        for tr in list(self.tracks):                                   # heldStep
            if not tr.held: continue
            tr.age += 1; shift_mask(tr.mask, dx, dy, mw, mh)
            if tr.age % p["HELD_GROW_EVERY"] == 0 and tr.age <= p["HELD_GROW_EVERY"] * p["HELD_GROW_MAX"]: dilate(tr.mask, mw, mh)
            if tr.age > p["HELD_MAX"] or (tr.mask[:mh, :mw] > 0).sum() < 20: tr.visible = False
            if tr.age > p["SEARCH_MAX"]: self.tracks.remove(tr)
        for tr, sb, pt in jobs:
            lo, sc = decode(emb_t, pts=[pt], box=sb[:4], out="single"); tr.frames += 1
            m = lo[0]; bb = mask_box(m, mw, mh); score = float(sc[0])
            jump = tr.frames > 1 and bb is not None and (bb[4] > 4 * tr.area or bb[4] < 0.2 * tr.area)
            if bb is None or score < 0.4 or jump:
                if self.mem:
                    tr.held = True; tr.age = 0; tr.visible = True; shift_mask(tr.mask, dx, dy, mw, mh); self.log.append(("lost_held", tr.oid))
                else: self.tracks.remove(tr); self.log.append(("lost", tr.oid))
                continue
            tr.mask = m.copy(); tr.score = score; tr.area = bb[4]; self.next_box(tr, bb, w, h)
        if self.mem: self.memory(emb, emb_t, w, h)
        hidden = [t.mask for t in self.tracks if not t.held or t.visible]
        u = np.zeros((256, 256), bool)
        for m in hidden: u |= m > -1
        return up2(u[:mh, :mw], w, h)

    def memory(self, emb, emb_t, w, h):
        p = self.p; mw, mh = w // 2, h // 2; wc, hc = (w + 7) // 8, (h + 7) // 8; mean = None
        for tr in self.tracks:
            if tr.held: continue
            due = tr.born or not tr.bank
            if not due: tr.since += 1; due = tr.since >= p["MEM_REFRESH"]
            if not due: continue
            drift = p.get("MEM_DRIFT") is not None and tr.bank
            if not drift and tr.score < p["MEM_FP_MIN_SCORE"]: continue
            if mean is None: mean = frame_mean(emb, wc, hc)
            fp = fingerprint(emb, mean, *cell_weights(tr.mask, mw, mh))
            if fp is None: continue
            c = best_cos(fp, tr.bank) if tr.bank else None
            if tr.probation and p.get("MEM_PROBATION") is not None:      # first check after a memory re-attach
                tr.probation = False; tr.since = 0
                self.log.append(("probation", tr.oid, c))
                if c < p["MEM_PROBATION"]:                 # not the object: remember it as a look-alike, back to the held region
                    tr.neg = ((tr.neg or []) + [fp])[-p["MEM_NEG"]:]; tr.mask, tr.age = tr.backup; tr.backup = None
                    tr.held = True; tr.visible = True; self.log.append(("probation_fail", tr.oid)); continue
                continue                                    # passed: no refresh from the first frames after a re-attach
            if drift and c < p["MEM_DRIFT"]:              # drift check (any score): the mask no longer looks like the object -> hold it, search
                tr.held = True; tr.age = 0; tr.visible = True; tr.since = 0; self.log.append(("lost_held", tr.oid)); self.log.append(("drift", tr.oid)); continue
            if drift: tr.since = 0                       # checked: next check / refresh in MEM_REFRESH frames
            if tr.score < p["MEM_FP_MIN_SCORE"]: continue
            if drift and touches_border(tr.mask, mw, mh): continue   # partly out of view: no refresh
            if c is not None: self.log.append(("mempos", tr.oid, c))
            tr.bank.append(fp); tr.bank = tr.bank[-p["MEM_BANK"]:]; tr.since = 0
        lost = [t for t in self.tracks if t.held and t.bank]
        if not lost: return
        self.nsearch = getattr(self, "nsearch", 0) + 1
        if self.nsearch % p["MEM_EVERY"]: return
        self.rr = getattr(self, "rr", -1) + 1; tr = lost[self.rr % len(lost)]
        if mean is None: mean = frame_mean(emb, wc, hc)
        sm = sim_map(emb, mean, tr.bank, wc, hc)
        if tr.neg: sn = sim_map(emb, mean, tr.neg, wc, hc); sm = np.where(sn >= sm, -1., sm)     # look-alike cells are not searched
        pts, pk = peaks(sm, wc, hc, VARIANTS[p["variant"]][0])
        if not pts: return
        m, sc = memory_prompt(emb_t, pts, p["variant"]); bb = mask_box(m, mw, mh)
        fp = fingerprint(emb, mean, *cell_weights(m, mw, mh)) if bb is not None else None
        ver = best_cos(fp, tr.bank) if fp is not None else -1.
        vneg = best_cos(fp, tr.neg) if (fp is not None and tr.neg) else -1.
        ok = ver >= p["MEM_VER_THR"] and vneg < ver and bb is not None and bb[4] <= 0.4 * mw * mh and 0.2 * tr.area < bb[4] < 5 * tr.area
        self.log.append(("search", tr.oid, ver, bool(ok)))
        if ok:
            if p.get("MEM_PROBATION") is not None: tr.backup = (tr.mask.copy(), tr.age); tr.probation = True
            tr.mask = m.copy(); tr.held = False; tr.age = 0; tr.visible = True; tr.frames = 0; tr.ref = [0., 0.]; tr.score = sc; tr.since = 0
            tr.area = bb[4]; self.next_box(tr, bb, w, h); self.log.append(("reattach", tr.oid))

    def state(self, oid):
        t = next((t for t in self.tracks if t.oid == oid), None)
        return "none" if t is None else ("held" if t.held else "tracked")

# ------------------------------------------------------------------ clips
def interior(m):
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); y, x = np.unravel_index(d.argmax(), d.shape); return float(x), float(y)

class Clip:
    """frames (list of paths or a video), times (s), gt: {oid: list of bool masks at the 512-frame size (h, w) or None}"""
    def __init__(self, name, frames, times, gt, w, h): self.name, self.frames, self.times, self.gt, self.w, self.h = name, frames, times, gt, w, h
    def image(self, i): return self.frames[i] if isinstance(self.frames[i], np.ndarray) else cv2.cvtColor(cv2.imread(self.frames[i]), cv2.COLOR_BGR2RGB)

def davis_clip(seq, fps=24.0, max_objects=4):
    fr = sorted(glob.glob(f"{DAVIS}/JPEGImages/480p/{seq}/*.jpg")); anns = [np.array(__import__("PIL.Image").Image.open(f.replace("JPEGImages", "Annotations").replace(".jpg", ".png"))) for f in fr]
    H, W = anns[0].shape; s = 512 / max(H, W); w, h = min(512, round(W * s)), min(512, round(H * s))
    oids = [int(o) for o in np.unique(anns[0]) if o not in (0, 255)][:max_objects]
    gt = {o: [cv2.resize((a == o).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) for a in anns] for o in oids}
    return Clip(f"davis_{seq}", fr, np.arange(len(fr)) / fps, gt, w, h)

def phone_clip(prefix):
    """<prefix>_raw.mp4 + _raw.csv (+ _gt.npz from the gt subcommand)"""
    cap = cv2.VideoCapture(prefix + "_raw.mp4"); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    ts = np.loadtxt(prefix + "_raw.csv", delimiter=",", skiprows=1, dtype=np.int64).reshape(-1, 2)[:, 1]
    n = min(len(frames), len(ts)); frames = frames[:n]; t = (ts[:n] - ts[0]) / 1e9
    _, w, h = letterbox512(frames[0]); gt = {}
    if os.path.exists(prefix + "_gt.npz"):
        z = np.load(prefix + "_gt.npz")
        for k in z.files: gt[int(k)] = [m if m.any() else None for m in z[k][:n]]
        gt = {o: [m if m is not None else np.zeros((h, w), bool) for m in v] for o, v in gt.items()}
    return Clip(os.path.basename(prefix), frames, t, gt, w, h)

# ------------------------------------------------------------------ simulation
def simulate(clip, enc, period_ms, latency_ms, memory, retap_s=None, params=P, oracle_tap=True, warmup_s=1.0):
    """run the app's loop on the frames it would have processed (period: the measured app frame period for 1 object); returns per-object
    leak statistics for the 'app' and 'held' output models"""
    T = clip.times; n = len(T); oids = list(clip.gt)
    present = {o: np.array([clip.gt[o][i].sum() >= MIN_PX for i in range(n)]) for o in oids}
    first = {o: int(np.argmax(present[o])) for o in oids if present[o].any()}
    if not first: return None
    start = min(first.values()); sim = AppSim(memory, params); results = []    # (frame index, hidden mask)
    last_t = -1e9; tapped = set(); lost_since = {}; retaps = 0
    for i in range(start, n):
        if T[i] - last_t < period_ms / 1000 - 1e-6: continue
        last_t = T[i]
        img = clip.image(i); emb, w, h = enc(img, key=f"{clip.name}_{i:05d}"); small, _, _ = letterbox512(img); et = to_t(emb)
        taps = []
        for o in oids:
            if o in first and o not in tapped and i >= first[o] and present[o][i]:
                taps.append((o, *interior(clip.gt[o][i]), clip.gt[o][i] if oracle_tap else None)); tapped.add(o)
            elif retap_s is not None and o in tapped and present[o][i]:
                st = sim.state(o)
                if st == "tracked": lost_since.pop(o, None)
                else:
                    lost_since.setdefault(o, T[i])
                    if T[i] - lost_since[o] >= retap_s: taps.append((o, *interior(clip.gt[o][i]), clip.gt[o][i] if oracle_tap else None)); lost_since.pop(o); retaps += 1
        results.append((i, sim.step(emb, et, small, w, h, taps)))
    end_t = T[-1] + (T[-1] - T[-2] if n > 1 else 0.04)
    t_eval = T[start] + warmup_s          # common evaluation window for every config: from warmup_s after the first tap to the end of the clip
    def stats(model):
        out = {}
        for o in oids:
            if o not in first: continue
            dur = 0.; leak = {t: 0. for t in TAUS}; exposed = 0.; over = 0.; nfr = 0; cov_sum = 0.
            if model == "app":         # each processed frame is shown until the next one; clipped to the window
                seq = [(results[k][0], results[k][1], (T[results[k + 1][0]] if k + 1 < len(results) else end_t) - max(T[results[k][0]], t_eval)) for k in range(len(results))]
                seq = [x for x in seq if x[2] > 0]
            else:                       # every camera frame, the latest mask finished latency_ms earlier
                seq = []; k = -1; rt = [T[r[0]] + latency_ms / 1000 for r in results]
                for i in range(start, n):
                    while k + 1 < len(results) and rt[k + 1] <= T[i] + 1e-9: k += 1
                    if T[i] < t_eval - 1e-9: continue
                    seq.append((i, results[k][1] if k >= 0 else np.zeros((clip.h, clip.w), bool), (T[i + 1] if i + 1 < n else end_t) - T[i]))
            for i, hid, dt in seq:
                if not present[o][i]:
                    if hid is not None: over += 0.
                    continue
                g = clip.gt[o][i]; unc = 1 - (g & hid).sum() / g.sum(); dur += dt; nfr += 1; cov_sum += 1 - unc
                for t in TAUS: leak[t] += dt * (unc > t)
                exposed += dt * (unc > 0.9)
                over += dt * (hid & ~g).sum() / hid.size
            if dur > 0: out[o] = dict(present_s=dur, frames=nfr, mean_cover=cov_sum / nfr, exposed=exposed / dur, overblur=over / dur, **{f"leak@{t}": leak[t] / dur for t in TAUS})
        return out
    ev = sim.log
    if end_t <= t_eval: return None
    return dict(clip=clip.name, processed=len(results), fps=len(results) / max(T[-1] - T[start], 1e-6), retaps=retaps,
                lost=sum(1 for e in ev if e[0] in ("lost", "lost_held")), reattach=sum(1 for e in ev if e[0] == "reattach"),
                searches=sum(1 for e in ev if e[0] == "search"), app=stats("app"), held=stats("held"),
                mempos=[e[2] for e in ev if e[0] == "mempos"], searchver=[(e[2], e[3]) for e in ev if e[0] == "search"])

def aggregate(runs, model):
    """time-weighted means over all objects of all clips"""
    rows = [(r[model][o]) for r in runs if r for o in r[model]]
    if not rows: return {}
    tot = sum(x["present_s"] for x in rows); keys = [k for k in rows[0] if k not in ("present_s", "frames")]
    a = {k: sum(x[k] * x["present_s"] for x in rows) / tot for k in keys}; a["objects"] = len(rows); a["present_s"] = tot; return a

# ------------------------------------------------------------------ memcheck (prompt variants + threshold)
def memcheck(args):
    seqs = open(f"{DAVIS}/ImageSets/2017/val.txt").read().split()[:args.nseq]; enc = Encoder(args.encoder); G = 15; res = {v: dict(pos=[], neg=[], iou=[], cov=[], hit=[]) for v in VARIANTS}
    banks_end = []
    def frame(s, k, cl):
        e, w, h = enc(cl.image(k), key=f"{cl.name}_{k:05d}"); return e, to_t(e), w, h
    clips = {s: davis_clip(s, max_objects=99) for s in seqs}
    def cands(bank, cl, k):
        e, et, w, h = frame(cl.name, k, cl); wc, hc = (w + 7) // 8, (h + 7) // 8; mean = frame_mean(e, wc, hc)
        pts, pk = peaks(sim_map(e, mean, bank, wc, hc), wc, hc, 3); out = {}
        for v in VARIANTS:
            m, sc = memory_prompt(et, pts, v); fp = fingerprint(e, mean, *cell_weights(m, w // 2, h // 2))
            out[v] = (m, best_cos(fp, bank) if fp is not None else -1.)
        return out, w, h
    for si, s in enumerate(seqs):
        cl = clips[s]
        for o, gts in cl.gt.items():
            if gts[0].sum() < MIN_PX * 4: continue
            bank_at = {}
            for j in range(0, len(gts), 5):
                if gts[j].sum() >= MIN_PX * 4:
                    e, et, w, h = frame(s, j, cl); m = np.full((256, 256), -10., np.float32)
                    m[:h // 2, :w // 2] = np.where(cv2.resize(gts[j].astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_AREA) > 0, 10., -10.)
                    fp = fingerprint(e, frame_mean(e, (w + 7) // 8, (h + 7) // 8), *cell_weights(m, w // 2, h // 2))
                    if fp is not None: bank_at[j] = fp
            for k in range(G, len(gts), 6):
                g = gts[k]
                if g.sum() < MIN_PX * 4: continue
                bank = [bank_at[j] for j in sorted(bank_at) if j <= k - G][-P["MEM_BANK"]:]
                if not bank: continue
                out, w, h = cands(bank, cl, k)
                for v, (m, ver) in out.items():
                    hm = up2(m[:h // 2, :w // 2] > 0, w, h)
                    u = (hm | g).sum(); r = res[v]; r["pos"].append(ver); r["iou"].append(float((hm & g).sum() / u) if u else 0.); r["cov"].append(float((hm & g).sum() / g.sum()))
            banks_end.append((s, [bank_at[j] for j in sorted(bank_at)][-P["MEM_BANK"]:]))
        print(f"memcheck {si + 1}/{len(seqs)} {s}", flush=True)
    for s, bank in banks_end:
        if not bank: continue
        si = seqs.index(s)
        for d in (5, 11, 19):
            t = seqs[(si + d) % len(seqs)]; cl = clips[t]; n = len(cl.frames)
            for k in list(range(0, n, max(n // 4, 1)))[:4]:
                out, _, _ = cands(bank, cl, k)
                for v, (m, ver) in out.items(): res[v]["neg"].append(ver)
    summary = {}
    for v, r in res.items():
        pos, neg = np.array(r["pos"]), np.array(r["neg"]); ths = np.unique(np.concatenate([pos, neg]))[::-1]
        tpr = np.array([(pos >= t).mean() for t in ths]); fpr = np.array([(neg >= t).mean() for t in ths])
        auc = float(np.trapezoid(np.concatenate([[0], tpr, [1]]), np.concatenate([[0], fpr, [1]])))
        def at(fa):
            ok = fpr <= fa; t = float(ths[ok].min()) if ok.any() else 1.0
            acc = pos >= t; good = np.array(r["iou"]) >= 0.5
            return dict(threshold=t, recall=float(acc.mean()), false_alarms=float((neg >= t).mean()), accepted_with_iou50=float(good[acc].mean()) if acc.any() else None)
        summary[v] = dict(n_pos=len(pos), n_neg=len(neg), auc=auc, miou=float(np.mean(r["iou"])), coverage=float(np.mean(r["cov"])), at_5pct=at(0.05), at_2pct=at(0.02), at_1pct=at(0.01),
                          pos_median=float(np.median(pos)), neg_median=float(np.median(neg)))
    os.makedirs(OUT, exist_ok=True); tag = enc.tag
    json.dump(dict(encoder=args.encoder, bank=P["MEM_BANK"], lost_frames=G, variants=summary), open(f"{OUT}/memcheck_{tag}.json", "w"), indent=1)
    np.savez(f"{OUT}/memcheck_{tag}_scores.npz", **{f"{v}_{k}": np.array(r[k]) for v, r in res.items() for k in ("pos", "neg", "iou")})
    print(json.dumps(summary, indent=1))

# ------------------------------------------------------------------ gt / device
def build_gt(args):
    """keyframes JSON: {"<oid>": {"<raw frame index>": [[x, y], ...] (positive clicks, raw-frame pixels) or "absent"}}; between keyframes
    the object is propagated with fp32 SAM (box + point from the previous mask, every frame); a tracking loss makes it absent until the next
    keyframe. Writes <prefix>_gt.npz and a contact sheet <prefix>_gt.jpg for checking."""
    clip = phone_clip(args.prefix); kf = json.load(open(args.keyframes)); enc = Encoder("torch:orig"); n = len(clip.frames)
    H, W = clip.frames[0].shape[:2]; s = clip.w / W; out = {}
    for o, keys in kf.items():
        keys = {int(k): v for k, v in keys.items()}; masks = [np.zeros((clip.h, clip.w), bool) for _ in range(n)]; sim = None
        for i in range(n):
            img = clip.image(i); emb, w, h = enc(img, key=f"{clip.name}_{i:05d}"); et = to_t(emb); small, _, _ = letterbox512(img)
            if i in keys:
                if keys[i] == "absent": sim = None; continue
                pts = [(x * s, y * s) for x, y in keys[i]]; sim = AppSim(False); sim.shift(small)
                lo, sc = decode(et, pts=pts); k = 1 + int(np.argmax(sc[1:4])) if len(pts) == 1 else 0
                if len(pts) > 1: lo, sc = decode(et, pts=pts, out="single"); k = 0
                tr = Track(int(o)); tr.mask = lo[k].copy(); tr.score = float(sc[k]); bb = mask_box(tr.mask, w // 2, h // 2); tr.area = bb[4]; tr.bank = []
                sim.next_box(tr, bb, w, h); sim.tracks = [tr]
            elif sim is not None:
                sim.step(emb, et, small, w, h)
                if not sim.tracks: sim = None; continue
            if sim is not None and sim.tracks: masks[i] = up2(sim.tracks[0].mask[:h // 2, :w // 2] > 0, w, h)
        out[str(o)] = np.stack(masks)
    np.savez_compressed(args.prefix + "_gt.npz", **out)
    idx = np.linspace(0, n - 1, 12).astype(int); tiles = []
    for i in idx:
        small, w, h = letterbox512(clip.image(i)); t = small.copy()
        for o, m in out.items(): t[m[i]] = (0.5 * t[m[i]] + [0, 127, 0]).astype(np.uint8)
        cv2.putText(t, str(i), (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2); tiles.append(cv2.resize(t, (w // 2, h // 2)))
    rows = [np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(2)]; cv2.imwrite(args.prefix + "_gt.jpg", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print("wrote", args.prefix + "_gt.npz", {o: int(m.reshape(n, -1).any(1).sum()) for o, m in out.items()}, "frames with the object")

def device(args):
    """the recording's own hide masks vs ground truth: each processed frame is matched to the raw frame with the same camera timestamp"""
    clip = phone_clip(args.prefix); raw_ts = np.loadtxt(args.prefix + "_raw.csv", delimiter=",", skiprows=1, dtype=np.int64).reshape(-1, 2)[:, 1]
    import csv
    rows = list(csv.DictReader(open(args.prefix + "_proc.csv"))); blob = open(args.prefix + "_masks.bin", "rb").read()
    pos = {int(t): i for i, t in enumerate(raw_ts)}; T = clip.times; per = []
    for k, r in enumerate(rows):
        i = pos.get(int(r["cam_ns"]))
        if i is None or i >= len(clip.frames): continue
        mw, mh = int(r["mw"]), int(r["mh"]); hid = np.zeros((clip.h, clip.w), bool)
        if mw > 0:
            nb = (mw * mh + 7) // 8; off = int(r["mask_offset"])
            for plane in (0, 1):
                bits = np.unpackbits(np.frombuffer(blob[off + plane * nb: off + (plane + 1) * nb], np.uint8), bitorder="little")[:mw * mh].reshape(mh, mw).astype(bool)
                hid |= up2(bits, clip.w, clip.h)
        t_next = int(rows[k + 1]["cam_ns"]) if k + 1 < len(rows) else int(r["cam_ns"]) + 33_000_000
        per.append((i, hid, (t_next - int(r["cam_ns"])) / 1e9, r))
    res = {}
    for o, g in clip.gt.items():
        dur = 0.; leak = {t: 0. for t in TAUS}; frames = []
        for i, hid, dt, r in per:
            if g[i].sum() < MIN_PX: continue
            unc = 1 - (g[i] & hid).sum() / g[i].sum(); dur += dt
            for t in TAUS: leak[t] += dt * (unc > t)
            frames.append(dict(raw=i, uncovered=round(float(unc), 3), kind=r["kind"], states=r["states"]))
        res[o] = dict(present_s=dur, **{f"leak@{t}": leak[t] / max(dur, 1e-9) for t in TAUS}, leak_frames=[f for f in frames if f["uncovered"] > 0.25])
    fps = len(per) / max((int(rows[-1]["cam_ns"]) - int(rows[0]["cam_ns"])) / 1e9, 1e-6)
    out = dict(prefix=args.prefix, processed_frames=len(per), raw_frames=len(clip.frames), fps=fps, objects=res)
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(f"{OUT}/device_{os.path.basename(args.prefix)}.json", "w"), indent=1)
    print(json.dumps({o: {k: v for k, v in r.items() if k != "leak_frames"} for o, r in res.items()}, indent=1), "fps", round(fps, 1))

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("memcheck"); a.add_argument("--encoder", default="onnx:sam_live/app/src/main/assets/l0_nal85_npu_int8_fused.onnx"); a.add_argument("--nseq", type=int, default=30)
    a = sub.add_parser("sim"); a.add_argument("--configs", default="scripts/leak_eval_models.json"); a.add_argument("--clips", default="davis:val")
    a.add_argument("--only", default=None, help="comma-separated config names"); a.add_argument("--retap", type=float, default=None); a.add_argument("--thr", type=float, default=None)
    a.add_argument("--probation", type=float, default=None, help="MEM_PROBATION override; < -1 disables the re-check after a re-attach")
    a.add_argument("--drift", type=float, default=None, help="MEM_DRIFT override; < -1 disables the drift check (behaviour before 2026-11-27 evening)")
    a.add_argument("--variant", default=None); a.add_argument("--tag", default="davis"); a.add_argument("--warmup", type=float, default=1.0)
    a = sub.add_parser("gt"); a.add_argument("prefix"); a.add_argument("keyframes")
    a = sub.add_parser("device"); a.add_argument("prefix")
    args = ap.parse_args()
    if args.cmd == "memcheck": return memcheck(args)
    if args.cmd == "gt": return build_gt(args)
    if args.cmd == "device": return device(args)
    cfg = json.load(open(args.configs)); names = args.only.split(",") if args.only else [k for k in cfg if not k.startswith("_")]
    params = dict(P)
    if args.thr is not None: params["MEM_VER_THR"] = args.thr
    if args.drift is not None: params["MEM_DRIFT"] = None if args.drift < -1 else args.drift
    if args.probation is not None: params["MEM_PROBATION"] = None if args.probation < -1 else args.probation
    if params.get("MEM_DRIFT") is None: params["MEM_PROBATION"] = None
    if args.variant: params["variant"] = args.variant
    clips = []
    for c in args.clips.split(","):
        if c == "davis:val": clips += [davis_clip(s) for s in open(f"{DAVIS}/ImageSets/2017/val.txt").read().split()]
        elif c.startswith("davis:"): clips.append(davis_clip(c[6:]))
        else: clips.append(phone_clip(c))
    encs = {}; allres = {}
    for nm in names:
        c = cfg[nm]; enc = encs.setdefault(c["encoder"], Encoder(c["encoder"]))
        for mem in (False, True):
            key = f"{nm}|mem={'on' if mem else 'off'}"; t0 = time.time()
            runs = [simulate(cl, enc, c["period_ms"], c["latency_ms"], mem, args.retap, params, warmup_s=args.warmup) for cl in clips]
            allres[key] = dict(config=c, app=aggregate(runs, "app"), held=aggregate(runs, "held"), lost=sum(r["lost"] for r in runs if r), reattach=sum(r["reattach"] for r in runs if r),
                               retaps=sum(r["retaps"] for r in runs if r), searches=sum(r["searches"] for r in runs if r), mean_fps=float(np.mean([r["fps"] for r in runs if r])),
                               per_clip=[{k: v for k, v in r.items() if k not in ("mempos", "searchver")} for r in runs if r],
                               mempos=[x for r in runs if r for x in r["mempos"]], searchver=[x for r in runs if r for x in r["searchver"]])
            a = allres[key]["app"]; hd = allres[key]["held"]
            print(f"{key:40s} app leak@0.25 {a.get('leak@0.25', 0):.3f} exposed {a.get('exposed', 0):.3f} | held leak@0.25 {hd.get('leak@0.25', 0):.3f} | lost {allres[key]['lost']} reattach {allres[key]['reattach']} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    tag = args.tag + (f"_retap{args.retap:g}" if args.retap is not None else "")
    json.dump(dict(params=params, retap_s=args.retap, warmup_s=args.warmup, results=allres), open(f"{OUT}/sim_{tag}.json", "w"), indent=1)
    with open(f"{OUT}/sim_{tag}.md", "w") as f:
        f.write(f"# Leak simulation: {args.clips} (retap {args.retap}, memory threshold {params['MEM_VER_THR']}, prompt {params['variant']}, evaluated from {args.warmup} s after the first tap)\n\n")
        f.write("| config | memory | period ms | app fps | app leak@0.05 | app leak@0.25 | app leak@0.5 | app exposed | held leak@0.25 | held exposed | over-blur | losses | re-attached | objects |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for key, r in allres.items():
            nm, mem = key.split("|"); a, hd = r["app"], r["held"]
            f.write(f"| {nm} | {mem[4:]} | {r['config']['period_ms']} | {r['mean_fps']:.1f} | {a.get('leak@0.05', 0):.3f} | {a.get('leak@0.25', 0):.3f} | {a.get('leak@0.5', 0):.3f} | {a.get('exposed', 0):.3f} | {hd.get('leak@0.25', 0):.3f} | {hd.get('exposed', 0):.3f} | {a.get('overblur', 0):.3f} | {r['lost']} | {r['reattach']} | {a.get('objects', 0)} |\n")
    print("wrote", f"{OUT}/sim_{tag}.json/.md")

if __name__ == "__main__":
    main()
