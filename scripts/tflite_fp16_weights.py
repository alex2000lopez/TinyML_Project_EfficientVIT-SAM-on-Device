"""float16 weight storage for a TFLite model with ai-edge-quantizer (litert env). usage: tflite_fp16_weights.py in.tflite out.tflite [min_weight_elements=0]

Used by lat_probes.sh: stores every weight tensor of a probe model as float16 (the recipe is ai-edge-quantizer's
weight-only int8 recipe with the bit width and dtype changed), which is the format the phone GPU models were timed in."""
import sys, warnings, copy
warnings.filterwarnings("ignore")
from ai_edge_quantizer import quantizer, recipe
r = recipe.weight_only_wi8_afp32()
for item in r:
    wc = item["op_config"]["weight_tensor_config"]
    wc["num_bits"] = 16
    wc["dtype"] = "FLOAT"
    wc.pop("granularity", None)
    wc["symmetric"] = False
    item["op_config"]["min_weight_elements"] = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    item["algorithm_key"] = "float_casting"
qt = quantizer.Quantizer(sys.argv[1])
qt.load_quantization_recipe(r)
res = qt.quantize()
res.export_model(sys.argv[2])
print("saved", sys.argv[2])
