"""Fit the per-group latency model (ms per hidden channel) from the phone probe timings.

Latency model used by netadapt_lat.py:
    latency = total_ms - sum over groups g of slope_g x (hidden channels removed in g)
For each group we take the 50 % probe: slope_g = (base - probe) / (channels removed). The 25 / 75 %
neck probes, s4_75 and all40 check how linear and additive the model is.
Input: outputs/latency_probes.csv (lat_probes.sh). Output: outputs/lat_slopes.json.

Note: the committed outputs/lat_slopes.json was edited by hand after this script: the slopes were
scaled x0.75 to match the all-groups-40 % probe, and the "block_slope" entries for the downsample
blocks come from lat_probes2.py (see the "note" fields in the JSON). Re-running this script
overwrites those edits.

usage (from the project root):
    python scripts/fit_slopes.py
"""
import csv, json, collections

# Paths (relative to the project root)
PROBES_CSV = "outputs/latency_probes.csv"
SLOPES_JSON = "outputs/lat_slopes.json"

rows = list(csv.DictReader(open(PROBES_CSV)))
rows = [r for r in rows if r["model"] and r["median_ms"]]
# median over the measurement rounds of each probe
d = collections.defaultdict(list)
for r in rows:
    d[r["model"]].append(float(r["median_ms"]))
med = {k: sorted(v)[len(v) // 2] for k, v in d.items()}
base = med["orig"]
hid = {"n": 4 * 256, "s1": 256, "s2": 512, "s3": 4 * 1024, "s4": 4 * 3072}          # total hidden channels per group
probe = {"n": ("n50", .5), "s1": ("s1_50", .5), "s2": ("s2_50", .5), "s3": ("s3_50", .5), "s4": ("s4_50", .5)}
slope = {g: max((base - med[t]) / (hid[g] * r), 0.0) for g, (t, r) in probe.items()}
# neck: use the 25/50/75 probes for a (possibly non-linear) check
print("medians", med)
print("slopes ms/channel", slope)
print("check n25,n75 predicted vs measured:", base - slope["n"] * .25 * hid["n"], med["n25"], base - slope["n"] * .75 * hid["n"], med["n75"], "| s4_75:", base - slope["s4"] * .75 * hid["s4"], med["s4_75"], "| all40:", base - sum(slope[g] * .4 * hid[g] for g in hid), med["all40"])
json.dump({"total_ms": base, "slope": slope, "block_ms": {"3": 0.6, "4": 2.0}, "res_factor": {"512": 1.0, "448": 0.94, "384": 0.73}}, open(SLOPES_JSON, "w"), indent=1)
