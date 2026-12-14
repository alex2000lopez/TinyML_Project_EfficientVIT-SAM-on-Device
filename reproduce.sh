#!/bin/bash
# One command to run the experiments that do not need the phone.
#
#   ./reproduce.sh              setup, data, our pruned encoder, int8 and int4/int8 quantization, accuracy and error tables
#
# Options (environment variables):
#   N=400        number of held-out COCO images to score (use N=20 for a quick smoke test)
#   MODEL=85     which of our pruned and distilled encoders to quantize: 85 (deployed, default) or 70
#   CKPT=x.pt    quantize your own encoder checkpoint ({"encoder": module}) instead
#   PY=python    use an existing Python 3.10 environment (requirements.txt) instead of creating .venv
#   WORK=dir     where models and embeddings are written (default ./work)
#
# Outputs: results/summary.md, results/baseline_and_int8.csv
# NPU latencies need a Snapdragon phone and Qualcomm's libraries, so they are not measured here (CODE_GUIDE.md, section 6).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
WORK=${WORK:-$ROOT/work}
N=${N:-400}
export TINYML_WORK=$WORK
mkdir -p "$WORK" results
step() { printf '\n=== %s ===\n' "$*"; }

# ---------------------------------------------------------------- Python environment
if [ -z "${PY:-}" ]; then
  if ! .venv/bin/python -c "import torch, onnxruntime" 2>/dev/null; then
    rm -rf .venv
    if command -v python3.10 >/dev/null; then
      step "creating .venv and installing requirements.txt"
      python3.10 -m venv .venv
    elif command -v conda >/dev/null; then
      step "creating a Python 3.10 environment with conda and installing requirements.txt"
      conda create -q -y -p "$ROOT/.venv" python=3.10
    else
      echo "Python 3.10 not found: install python3.10 or conda, or set PY to a Python 3.10 environment"; exit 1
    fi
    .venv/bin/python -m pip -q install -r requirements.txt
  fi
  PY=$ROOT/.venv/bin/python
fi
export PY

# ---------------------------------------------------------------- code, checkpoint, data
if [ ! -d efficientvit ]; then
  step "cloning EfficientViT and applying our patch"
  git clone -q https://github.com/mit-han-lab/efficientvit.git
  git -C efficientvit checkout -q de7d7733cc0329f391b33f1f459271562ec27bd5
  git -C efficientvit apply "$ROOT/patches/efficientvit.patch"
fi
CKDIR=efficientvit/assets/checkpoints/efficientvit_sam
if [ ! -f $CKDIR/efficientvit_sam_l0.pt ]; then
  step "downloading the EfficientViT-SAM L0 checkpoint (139 MB)"
  mkdir -p $CKDIR
  curl -L --fail -o $CKDIR/efficientvit_sam_l0.pt https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
fi
if [ ! -f data/coco/annotations/instances_val2017.json ]; then
  step "downloading COCO val2017 annotations (241 MB)"
  mkdir -p data/coco
  curl -L --fail -o data/coco/annotations.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q -o data/coco/annotations.zip annotations/instances_val2017.json -d data/coco && rm data/coco/annotations.zip
fi
if [ ! -f data/coco/subset_ids.json ]; then
  step "downloading the fixed 500-image COCO subset"
  $PY scripts/get_coco_subset.py
fi
mkdir -p outputs/phone
[ -f outputs/phone/input.f32 ] || $PY scripts/make_phone_inputs.py 512 1 outputs/phone/input.f32 >/dev/null   # tracing input of the export
[ -f "$WORK/in$N.f32" ] || $PY scripts/make_phone_inputs.py 512 "$N" "$WORK/in$N.f32" >/dev/null

# ---------------------------------------------------------------- experiments
export RESULTS_CSV=$ROOT/results/baseline_and_int8.csv
rm -f "$RESULTS_CSV"
step "fp32 baseline on $N held-out images"
$PY -W ignore scripts/eval_phone_emb.py none "$N" fp32_baseline --fp32 | tail -1

M=$WORK/models; mkdir -p "$M"
MODEL=${MODEL:-85}
if [ -z "${CKPT:-}" ]; then
  case $MODEL in
    85) NAME=nal85_pd4k.pt; ID=1fSyYGc9JdL_aN_u6emtlNW3c9QUtULmd; SHA=0cf331664fd549375bb3deb09abf428c140a3ec4bb862e90dd5b438cdc6e33bb ;;
    70) NAME=nal70_from85_e8k_pd4k.pt; ID=1KOdPBdW43T13SY4_DwdF_z1suuHYdZWB; SHA=d9dd3f0bd99c1bcf16990949303ca193bc8d652113f3b3777c9240c1cf2d6a04 ;;
    *) echo "MODEL must be 85 or 70"; exit 1 ;;
  esac
  CKPT=$WORK/checkpoints/$NAME
  if [ ! -f "$CKPT" ]; then
    step "downloading our pruned $MODEL% encoder"
    mkdir -p "$WORK/checkpoints"
    curl -L --fail -o "$CKPT.part" "https://drive.usercontent.google.com/download?id=$ID&export=download&confirm=t"
    echo "$SHA  $CKPT.part" | shasum -a 256 -c - >/dev/null || { echo "checksum mismatch: download $NAME by hand (link in README.md) into $WORK/checkpoints"; exit 1; }
    mv "$CKPT.part" "$CKPT"
  fi
fi
step "export the encoder as an NPU-ready ONNX graph"
bash scripts/export_npu_encoder.sh "$CKPT" "$M/enc_fp32.onnx"
step "COCO accuracy of the pruned fp32 model on $N images"
$PY -W ignore scripts/run_onnx_batch.py "$M/enc_fp32.onnx" "$WORK/in$N.f32" "$WORK/emb.f32" "$N" >/dev/null
$PY -W ignore scripts/apply_ln_batch.py "$CKPT" "$WORK/emb.f32" "$WORK/emb_ln.f32" "$N" >/dev/null
$PY -W ignore scripts/eval_phone_emb.py "$WORK/emb_ln.f32" "$N" pruned_fp32 | tail -1
step "GPTQ int8 weights (32 calibration images)"
$PY -W ignore scripts/gptq_onnx.py "$M/enc_fp32.onnx" "$M/enc_g8.onnx" | tail -3
step "16-bit activations, attention core kept in fp16"
$PY -W ignore scripts/quantize_qnn_centered.py "$M/enc_g8.onnx" "$M/enc_qdq.onnx" --act u16 --wt i8 --n 32 --excl_nodes "$(cat outputs/quant/attn_core_nodes.txt)" | tail -1
$PY -W ignore scripts/snap_qdq.py "$M/enc_qdq.onnx" "$M/enc_g8.onnx" "$M/enc_g8.onnx.scales.npz" "$M/enc_int8.onnx" | tail -1
step "embedding error of the int8 model vs fp32"
ERR=$($PY -W ignore scripts/qdq_err.py "$M/enc_fp32.onnx" "$M/enc_int8.onnx" "$CKPT" 8 | tail -1)
echo "$ERR"
step "quantization ablation (report Fig. 2b)"
CORE=$(cat outputs/quant/attn_core_nodes.txt)
$PY -W ignore scripts/quantize_qnn_centered.py "$M/enc_fp32.onnx" "$M/plain.onnx" --act u16 --wt i8 --n 32 --excl_nodes "$CORE" | tail -1
E_PLAIN=$($PY -W ignore scripts/qdq_err.py "$M/enc_fp32.onnx" "$M/plain.onnx" "$CKPT" 8 | tail -1)
$PY -W ignore scripts/quantize_qnn_centered.py "$M/enc_g8.onnx" "$M/u16_qdq.onnx" --act u16 --wt i8 --n 32 | tail -1
$PY -W ignore scripts/snap_qdq.py "$M/u16_qdq.onnx" "$M/enc_g8.onnx" "$M/enc_g8.onnx.scales.npz" "$M/u16.onnx" | tail -1
E_U16=$($PY -W ignore scripts/qdq_err.py "$M/enc_fp32.onnx" "$M/u16.onnx" "$CKPT" 8 | tail -1)
export E_PLAIN E_U16
step "COCO accuracy of the int8 model on $N images (ONNX Runtime on the CPU)"
$PY -W ignore scripts/run_onnx_batch.py "$M/enc_int8.onnx" "$WORK/in$N.f32" "$WORK/emb.f32" "$N" >/dev/null
$PY -W ignore scripts/apply_ln_batch.py "$CKPT" "$WORK/emb.f32" "$WORK/emb_ln.f32" "$N" >/dev/null
$PY -W ignore scripts/eval_phone_emb.py "$WORK/emb_ln.f32" "$N" int8_gptq | tail -1

step "int4/int8 mix: GPTQ int4 weights and per-layer sensitivity (a few minutes)"
WBITS=4 CLIP=mse $PY -W ignore scripts/gptq_onnx.py "$M/enc_fp32.onnx" "$M/g4.onnx" | tail -1
$PY -W ignore scripts/mixed_w4.py "$M/enc_fp32.onnx" "$M/enc_g8.onnx" "$M/g4.onnx" "$CKPT" "$M/mixed.json" | tail -1
$PY -W ignore scripts/make_mixed.py "$M/enc_g8.onnx" "$M/g4.onnx" "$M/mixed.json" 32 "$M/mix32.onnx" | tail -1
# GPTQ scales of the mix: int4 scale for the 32 int4 layers, int8 scale for the others
$PY -c "import sys,json,numpy as np; m=sys.argv[1]; b=json.load(open(m+'/mix32.onnx.bits.json')); s8=np.load(m+'/enc_g8.onnx.scales.npz'); s4=np.load(m+'/g4.onnx.scales.npz'); np.savez(m+'/mix32.onnx.scales.npz', **{k:(s4 if b[k]==4 else s8)[k] for k in s8.files})" "$M"
$PY -W ignore scripts/quantize_qnn_centered.py "$M/mix32.onnx" "$M/mix_qdq.onnx" --act u16 --wt i8 --n 32 --excl_nodes "$CORE" | tail -1
$PY -W ignore scripts/snap_qdq.py "$M/mix_qdq.onnx" "$M/mix32.onnx" "$M/mix32.onnx.scales.npz" "$M/enc_mix.onnx" | tail -1
step "COCO accuracy of the int4/int8 mix on $N images"
$PY -W ignore scripts/run_onnx_batch.py "$M/enc_mix.onnx" "$WORK/in$N.f32" "$WORK/emb.f32" "$N" >/dev/null
$PY -W ignore scripts/apply_ln_batch.py "$CKPT" "$WORK/emb.f32" "$WORK/emb_ln.f32" "$N" >/dev/null
$PY -W ignore scripts/eval_phone_emb.py "$WORK/emb_ln.f32" "$N" int4_mix | tail -1

# ---------------------------------------------------------------- summary
$PY - "$ERR" "$N" <<'EOF'
import csv, os, sys
rows = list(csv.DictReader(open("results/baseline_and_int8.csv")))
get = lambda tag, p: next(r["mIoU"] for r in rows if r["tag"] == tag and r["prompt"] == p)
size = os.path.getsize(os.path.join(os.environ["TINYML_WORK"], "models", "enc_int8.onnx")) / 1e6
out = [f"# Reproduced results ({sys.argv[2]} held-out COCO images)", "",
       "| model | box | click best-of-3 | click centre | click random |", "|---|---|---|---|---|"]
for tag, name in [("fp32_baseline", "fp32 original"), ("pruned_fp32", "pruned fp32"), ("int8_gptq", "pruned, int8 GPTQ (attention core fp16)"), ("int4_mix", "pruned, int4/int8 mix (32 layers int4)")]:
    out.append("| " + " | ".join([name] + [get(tag, p) for p in ("box", "pt_center_multi", "pt_center", "pt_random")]) + " |")
mix = os.path.getsize(os.path.join(os.environ["TINYML_WORK"], "models", "enc_mix.onnx")) / 1e6
out += ["", f"int8 encoder file: {size:.1f} MB, int4/int8 mix: {mix:.1f} MB", "", "## Embedding error vs fp32 (report Fig. 2b)", "", "| quantization | error |", "|---|---|"]
err = lambda s: s.split("after LN")[1].split()[0]
out += [f"| plain rounding, attention in fp16 | {err(os.environ['E_PLAIN'])} |", f"| GPTQ, attention in uint16 | {err(os.environ['E_U16'])} |",
        f"| GPTQ, attention in fp16 (ours) | {err(sys.argv[1])} |", "",
        "Phone NPU latencies are in outputs/final/*.csv."]
open("results/summary.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
EOF
