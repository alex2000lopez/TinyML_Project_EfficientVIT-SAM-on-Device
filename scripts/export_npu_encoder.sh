#!/bin/bash
# Phone NPU encoder ONNX (the graph used by the app's l0_*_npu.onnx assets): rewritten LiteRT-friendly graph, no centering, GELU tail mask
# (x < -4 -> 0) on the post-depthwise GELUs of stages 3 and 4, simplified. usage: export_npu_encoder.sh ckpt.pt out.onnx
#
# Step 1: export_onnx_litert_graph.py traces the encoder (up to the neck, no final LayerNorm) with
#         the NPU rewrites: no mean-centering (it does not matter on the NPU) and the GELU tail mask
#         on the 10 post-depthwise GELUs of stages 3-4 (the HTP's native Gelu is inaccurate for x < -4).
# Step 2: onnxsim (simplify_qdq.py) folds constants and removes the shape ops of the export.
# It runs from the repository root; RES=<R> is passed through to export at another input resolution.

# Repository root (every path below is relative to it) and the Python environment
cd "$(dirname "$0")/.."
PY=${PY:-python}                      # the env with torch, onnx and onnxsim (requirements.txt)

# 1) export with the NPU rewrites, 2) simplify, 3) remove the intermediate file
$PY -W ignore scripts/export_onnx_litert_graph.py ${2%.onnx}_raw.onnx --enc $1 --nocenter --tail=-4 --tail_in=backbone.stages.3,backbone.stages.4 --tail_contains=depth_conv > /dev/null 2>&1 \
 && $PY -W ignore -I scripts/simplify_qdq.py ${2%.onnx}_raw.onnx $2 > /dev/null 2>&1 && rm -f ${2%.onnx}_raw.onnx && echo "exported $2"
