#!/bin/bash
# exports every probe encoder, then measures phone GPU latency (2 rounds, rotated order, <=34 C) -> outputs/latency_probes.csv
#
# Step 2 of latency-aware pruning (after lat_probes.py built the probes):
#   - every probe is exported as a LiteRT GPU model (litert_pieces.py + tflite_fp16_weights.py, in the
#     separate tinyml_litert env),
#   - each one is timed on the phone GPU with benchmark_model, 60 runs after 15 warm-ups, waiting until
#     the battery is <= 34.0 C; two rounds, the second in reverse order, to average out thermal drift.
# Needs the phone (adb). TAGS / OUT can be overridden (lat_probes2.py probes: TAGS="ds0_50 ..." OUT=outputs/latency_probes2.csv).
# Repository root (every path below is relative to it) and the settings of this run
cd "$(dirname "$0")/.."
PL=${PL:-python}                                        # the env for LiteRT (requirements_litert.txt)
S=${S:-$HOME/tinyml_work}                               # directory with the probe encoders (probe/<tag>.pt) written by lat_probes.py
D=/data/local/tmp/evit_litert                           # working directory on the phone
OUT=${OUT:-outputs/latency_probes.csv}
TAGS="${TAGS:-n50 n75 n25 s1_50 s2_50 s3_50 s4_50 s4_75 n50_odd all40}"
# export (tinyml_litert env)
for t in $TAGS; do mkdir -p $S/probe/x_$t
  $PL -W ignore scripts/litert_pieces.py 512 $S/probe/x_$t --enc $S/probe/$t.pt --center-all --bicubic --full-only 2>&1 | grep -E "exported|Error"
  $PL -W ignore scripts/tflite_fp16_weights.py $S/probe/x_$t/FULL.tflite $S/probe/x_$t/enc_fp16w.tflite >/dev/null 2>&1; done
echo exports done
# battery temperature in 0.1 C
temp(){ adb shell "dumpsys battery | grep -E '^ +temperature'" | tr -d '\r ' | cut -d: -f2; }
adb shell am force-stop com.tinyml.samlive
adb push deliverables/l0_encoder_litert_gpu_fp16weights.tflite $D/m_orig.tflite >/dev/null
for t in $TAGS; do adb push $S/probe/x_$t/enc_fp16w.tflite $D/m_$t.tflite >/dev/null; done
# timing rounds
echo "round,model,median_ms,temp" > $OUT; r=0
for ord in "orig $TAGS" "$(echo $TAGS | tr ' ' '\n' | tail -r | tr '\n' ' ') orig"; do r=$((r+1))
  for n in $ord; do
    for i in $(seq 1 90); do [ "$(temp)" -le 340 ] && break; sleep 10; done
    out=$(adb shell "cd $D && ./benchmark_model --graph=m_$n.tflite --use_gpu=true --gpu_precision_loss_allowed=true --num_runs=60 --warmup_runs=15 2>&1" | grep "count=" | tail -1)
    med=$(sed -E 's/.*median=([0-9]+).*/\1/' <<< "$out"); echo "$r,$n,$(echo "scale=1;${med:-0}/1000"|bc),$(temp)" >> $OUT; sleep 12
  done; done
adb shell "rm -f $D/m_*.tflite"; echo done >> $OUT
