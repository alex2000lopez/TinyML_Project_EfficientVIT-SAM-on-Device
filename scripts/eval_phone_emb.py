"""COCO mask evaluation using image embeddings computed ON THE PHONE (or by any other runtime).

The phone runs only the encoder (our batch benchmark tool, over the 400 held-out inputs) and writes the
embeddings to a float32 file. Here we inject those embeddings into the predictor instead of running
the Mac encoder, and the prompt encoder, mask decoder and post-processing run on the Mac in fp32.
So the score measures exactly what the phone's encoder produced. The embeddings must be after the
final LayerNorm2d (fused models output that directly; for unfused models apply_ln_batch.py first).

usage (from the project root):
    python scripts/eval_phone_emb.py emb.f32 N tag [--fp32 [--patched]]
  N images = subset ids[100:100+N]; appends to results_phone.csv
  --fp32 evaluates the Mac fp32 encoder on the same images as the reference
"""
import sys, json, csv, os, numpy as np, torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "efficientvit")
from pycocotools.coco import COCO
from segment_anything.utils.transforms import ResizeLongestSide
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
import eval as E
from qlib import load_model

# Paths (relative to the project root)
COCO_ANNOTATIONS = "data/coco/annotations/instances_val2017.json"
SUBSET_IDS = "data/coco/subset_ids.json"
COCO_IMAGES = "data/coco/val2017"
RESULTS_CSV = os.environ.get("RESULTS_CSV", "results_phone.csv")

dev = torch.device(os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
model = load_model(dev)
N = int(sys.argv[2])
tag = sys.argv[3]
coco = COCO(COCO_ANNOTATIONS)
ids = json.load(open(SUBSET_IDS))[100:100 + N]


class Injected(EfficientViTSamPredictor):
    """Predictor whose set_image() skips the encoder and uses the next precomputed embedding."""

    def __init__(self, model, emb):
        super().__init__(model)
        self.emb, self.k = emb, 0

    def set_image(self, image, image_format="RGB"):
        self.reset_image()
        h, w = image.shape[:2]
        self.original_size = (h, w)
        self.input_size = ResizeLongestSide.get_preprocess_shape(h, w, long_side_length=self.model.image_size[0])
        self.features = torch.from_numpy(self.emb[self.k]).unsqueeze(0).to(self.device)
        self.k += 1
        self.is_image_set = True


if "--fp32" in sys.argv:
    if "--patched" in sys.argv:
        import litertpatch

        litertpatch.enable(model)
    pred = EfficientViTSamPredictor(model)
else:
    pred = Injected(model, np.fromfile(sys.argv[1], np.float32).reshape(N, 256, 64, 64))
with torch.no_grad():
    rec, bg, te, td = E.run(pred, coco, ids, COCO_IMAGES, np.random.default_rng(0))
S = E.summarize(rec)
new = not os.path.exists(RESULTS_CSV)
with open(RESULTS_CSV, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["tag", "n_images", "prompt", "n_objects", "mIoU", "mIoU_S", "mIoU_M", "mIoU_L"])
    for k, r in S.items():
        w.writerow([tag, N, k, r["n"], f"{r['mIoU']:.2f}", f"{r['mIoU_S']:.2f}", f"{r['mIoU_M']:.2f}", f"{r['mIoU_L']:.2f}"])
print(tag, " | ".join(f"{k} {S[k]['mIoU']:.2f}" for k in ("box", "pt_center_multi", "pt_center", "pt_random")))
