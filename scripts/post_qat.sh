#!/bin/bash
# After weight QAT (distill_prompt.py WQ=4): export the QAT checkpoint as the NPU graph, quantize it
# (A16, attention core float), snap the exact QAT grid, then report the embedding error vs fp32, the
# file size and the COCO score on the 400 held-out images (Mac ORT CPU).
# usage: post_qat.sh ckpt.pt tag [ref_fp32.onnx] [ln_ckpt]  -> export, A16/W4 QDQ with the exact QAT grid, error vs fp32, size, COCO 400
# Repository root (every path below is relative to it) and the Python environment
cd "$(dirname "$0")/.."
PY=${PY:-python}                      # the env with torch, onnx and onnxruntime (requirements.txt)
Q=${Q:-$HOME/tinyml_work/qsens}       # build directory for the quantized models (outside the repo)
mkdir -p "$Q"
ATTN=outputs/quant/attn_core_nodes.txt   # LiteMLA attention-core nodes that stay in fp16
# arguments: CK = QAT checkpoint, T = output tag, REF = fp32 NPU graph to compare with, LNCK = checkpoint whose final LayerNorm is applied
CK=$1
T=$2
REF=${3:-$HOME/tinyml_work/models/nal85m_npu.onnx}
LNCK=${4:-$CK}
W=${W:-$HOME/tinyml_work}              # input / embedding files (see CODE_GUIDE.md)
# 1) NPU graph with the QAT weights (already on the int grid)
bash scripts/export_npu_encoder.sh $CK $Q/$T.onnx
$PY -W ignore scripts/qdq_err.py $REF $Q/$T.onnx $LNCK 8 2>&1 | tail -1 | sed 's|.*/|grid weights, fp32 acts: |'
# 2) QDQ model, then 3) our exact QAT grid + requantized biases
$PY -W ignore scripts/quantize_qnn_centered.py $Q/$T.onnx $Q/q_$T.onnx --act u16 --wt i8 --n 32 --excl_nodes $(cat $ATTN) > /dev/null 2>&1
$PY -W ignore scripts/snap_qdq.py $Q/q_$T.onnx $Q/$T.onnx $CK $Q/q_${T}_snap.onnx 2>&1 | tail -1
$PY -W ignore scripts/qdq_err.py $REF $Q/q_${T}_snap.onnx $LNCK 8 2>&1 | tail -1 | sed 's|.*/|real QDQ: |'
ls -la $Q/q_${T}_snap.onnx | awk '{print "size " $5/1e6 " MB"}'
# 4) COCO: embeddings of the 400 held-out images, final LayerNorm, masks with the Mac decoder
$PY -W ignore scripts/run_onnx_batch.py $Q/q_${T}_snap.onnx $W/in400.f32 $W/emb400_$T.f32 400 > /dev/null
$PY -W ignore scripts/apply_ln_batch.py $LNCK $W/emb400_$T.f32 $W/emb400_${T}_ln.f32 400 > /dev/null
$PY -W ignore scripts/eval_phone_emb.py $W/emb400_${T}_ln.f32 400 $T 2>&1 | tail -1
