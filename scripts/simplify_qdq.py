"""Simplify an exported ONNX graph with onnxsim and report the node counts.

onnxsim folds constants and removes redundant shape ops left by torch.onnx.export, which gives
the small static graph that ORT QNN maps well onto the NPU (e.g. 212 nodes for the original L0
encoder). Despite the name it is used for the fp32 graphs (export_npu_encoder.sh), not only QDQ.

usage (from the project root):
    python scripts/simplify_qdq.py in.onnx out.onnx
"""
import sys, onnx, collections
from onnxsim import simplify

m = onnx.load(sys.argv[1])
s, ok = simplify(m)
c = collections.Counter(n.op_type for n in s.graph.node)
print("check", ok, "nodes", len(m.graph.node), "->", len(s.graph.node), dict(c.most_common(10)))
onnx.save(s, sys.argv[2])
