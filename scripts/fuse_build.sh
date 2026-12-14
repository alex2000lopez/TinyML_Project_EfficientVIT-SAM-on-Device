#!/bin/bash
# Builds a shipped, fused NPU encoder from a GPTQ (or mixed int4/int8) fp32 model:
#   fuse_io.py            uint8 RGBA input + normalization and final LayerNorm2d inside the graph
#   quantize_qnn_centered A16 activations, int8 weights, 32 calibration images; the attention core
#                         (attn_core_nodes.txt) and the 14 fused pre/post nodes stay float (fp16 on the HTP)
#   snap_qdq.py           exact GPTQ grid (int8 / int4) + biases requantized to act_scale x weight_scale
#   qdq_std_domain.py     Q/DQ in the standard ONNX domain, opset 21 (what the phone runs)
# It runs from the repository root and writes into $Q (default ~/tinyml_work/qsens).
# usage: fuse_build.sh grid.onnx scales.npz ln_ckpt tag  -> $Q/q_fz_<tag>_bstd.onnx (fused uint8-in / LN-out QDQ with exact GPTQ grid + biases)
# Repository root (every path below is relative to it) and the Python environment
cd "$(dirname "$0")/.."
PY=${PY:-python}                      # the env with torch, onnx and onnxruntime (requirements.txt)
Q=${Q:-$HOME/tinyml_work/qsens}       # build directory for the quantized models (outside the repo)
mkdir -p "$Q"
ATTN=outputs/quant/attn_core_nodes.txt   # LiteMLA attention-core nodes that stay in fp16
# arguments: G = GPTQ fp32 onnx, S = its .scales.npz, CK = checkpoint whose final LayerNorm is fused, T = output tag
G=$1
S=$2
CK=$3
T=$4
$PY -W ignore scripts/fuse_io.py $G $CK $Q/fz_$T.onnx > /dev/null
# nodes kept in float: the LiteMLA attention core + the fused front/back nodes written by fuse_io.py
X=$(cat $ATTN),$(cat $Q/fz_$T.onnx.fused_nodes.txt)
$PY -W ignore scripts/quantize_qnn_centered.py $Q/fz_$T.onnx $Q/q_fz_$T.onnx --act u16 --wt i8 --n 32 --rgba --excl_nodes $X > /dev/null 2>&1
$PY -W ignore scripts/snap_qdq.py $Q/q_fz_$T.onnx $Q/fz_$T.onnx $S $Q/q_fz_${T}_b.onnx > /dev/null 2>&1
$PY scripts/qdq_std_domain.py $Q/q_fz_${T}_b.onnx $Q/q_fz_${T}_bstd.onnx > /dev/null
ls -la $Q/q_fz_${T}_bstd.onnx | awk '{printf "%s %.1f MB\n", $9, $5/1e6}'
