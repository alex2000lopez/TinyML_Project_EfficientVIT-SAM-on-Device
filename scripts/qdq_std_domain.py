"""Move QuantizeLinear / DequantizeLinear nodes from the com.microsoft domain to the standard ONNX domain.

Why
---
ORT's quantizer writes 16-bit Q/DQ nodes in its own `com.microsoft` domain, because before opset 21
standard ONNX had no uint16 / int4 Q/DQ. Opset 21 supports uint16 activations and int4 weights
natively, so we move the nodes to the standard domain and raise the opset to 21. These are the
`_bstd` / `_std` files that run on the phone. The Mac error does not change.
Graphs with an older opset (e.g. the decoder) are copied unchanged.

usage (from the project root):
    python scripts/qdq_std_domain.py in.onnx out.onnx
"""
import sys, onnx

in_path, out_path = sys.argv[1], sys.argv[2]
model = onnx.load(in_path)
n_moved = 0
if next(opset.version for opset in model.opset_import if opset.domain in ("", "ai.onnx")) < 21:   # older-opset graph (e.g. the decoder): keep as is
    onnx.save(model, out_path)
    print("opset < 21: copied unchanged ->", out_path)
    sys.exit(0)
for node in model.graph.node:
    if node.op_type in ("QuantizeLinear", "DequantizeLinear") and node.domain == "com.microsoft":
        node.domain = ""
        n_moved += 1
for opset in model.opset_import:
    if opset.domain in ("", "ai.onnx"):
        opset.version = max(opset.version, 21)
onnx.checker.check_model(model)
onnx.save(model, out_path)
print("moved", n_moved, "Q/DQ nodes to the standard domain ->", out_path)
