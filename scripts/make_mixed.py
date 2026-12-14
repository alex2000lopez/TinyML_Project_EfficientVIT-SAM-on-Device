"""Build an int4/int8 mixed-precision model from two GPTQ outputs of the same encoder.

The conv weights are taken from the 8-bit GPTQ model, except the first K convs of the greedy
order found by mixed_w4.py, which take their 4-bit GPTQ weights. The shipped "mix" models use
K = 32 (15.9 MB for the 85 % model, 13.4 MB for the 70 % model).
We also write out.onnx.bits.json so that snap_qdq.py knows which weights are int4.

usage (from the project root):
    python scripts/make_mixed.py g8.onnx g4.onnx mixed.json K out.onnx
"""
import sys, json, onnx
from onnx import numpy_helper

g8_path, g4_path, mixed_json, n_int4, out_path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
# the K convs that cost the least error per parameter when moved to 4 bits
int4_weights = json.load(open(mixed_json))["order"][:n_int4]
model = onnx.load(g8_path)
int4_inits = {init.name: init for init in onnx.load(g4_path).graph.initializer}
for init in model.graph.initializer:
    if init.name in int4_weights:
        init.CopyFrom(int4_inits[init.name])
onnx.save(model, out_path)
bits = json.load(open(g8_path + ".bits.json"))
bits.update({name: 4 for name in int4_weights})
json.dump(bits, open(out_path + ".bits.json", "w"))
print("saved", out_path, n_int4, "convs 4-bit")
