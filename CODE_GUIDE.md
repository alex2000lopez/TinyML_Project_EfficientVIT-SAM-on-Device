# Code guide

`./reproduce.sh` runs the baseline and the quantization of our pruned encoder (see `README.md`). This guide lists the
scripts for the other experiments. Run them from the repository root with the packages in `requirements.txt`.

## Setup

`reproduce.sh` downloads EfficientViT (with `patches/efficientvit.patch`), the L0 checkpoint, COCO val2017 and our pruned
checkpoints. The checkpoints are also on
[Google Drive](https://drive.google.com/drive/folders/1a5p4f-FDb15f7Yi4600jZeO7RMG1w489?usp=sharing). Work files go to
`~/tinyml_work` (override with `TINYML_WORK`). The object-memory and exposure scripts also need DAVIS 2017
(trainval, 480p) in `~/tinyml_work/datasets/davis_dl/DAVIS`.

Run `./reproduce.sh` first: it creates the Python environment and downloads the data used below. Then:

```bash
export PATH="$PWD/.venv/bin:$PATH"
M=~/tinyml_work/models; mkdir -p $M ~/tinyml_work/ckpt
CK=work/checkpoints/nal85_pd4k.pt
```

The commands below follow each script's usage notes. Apart from the parts that `reproduce.sh` covers, we have not re-run
them end to end in this repository.

## Scripts per experiment

| experiment | scripts |
|---|---|
| baseline and COCO evaluation | `eval.py`, `eval_phone_emb.py`, `run_onnx_batch.py`, `apply_ln_batch.py` |
| NPU graph | `export_npu_encoder.sh`, `export_onnx_litert_graph.py`, `litertpatch.py` |
| latency-aware pruning | `lat_probes.py`, `lat_probes2.py`, `lat_probes.sh`, `fit_slopes.py`, `netadapt_lat.py`, `prune_to_history.py` |
| distillation | `retrain_policy.py`, `distill_prompt.py` (`get_coco_extra.py` for the extra images) |
| quantization | `qsens.py`, `gptq_onnx.py`, `quantize_qnn_centered.py`, `snap_qdq.py`, `qdq_err.py` |
| int4 and QAT | `mixed_w4.py`, `make_mixed.py`, `post_qat.sh` |
| operator fusion | `fuse_io.py`, `fuse_build.sh`, `fused_err.py` |
| decoder on the NPU | `export_decoder_npu.py`, `eval_dec_npu.py` |
| object memory and exposure | `objmem_test.py`, `leak_eval.py` |

## Latency-aware pruning and distillation

This needs a Snapdragon phone connected with `adb`, with LiteRT's `benchmark_model` in `/data/local/tmp/evit_litert`,
and a second environment with `requirements_litert.txt` for the LiteRT export (`PL` below).

```bash
PL=/path/to/litert-env/bin/python
python scripts/lat_probes.py                                                 # probe models -> ~/tinyml_work/probe
mkdir -p ~/tinyml_work/probe/orig deliverables
$PL scripts/litert_pieces.py 512 ~/tinyml_work/probe/orig --center-all --bicubic --full-only
$PL scripts/tflite_fp16_weights.py ~/tinyml_work/probe/orig/FULL.tflite deliverables/l0_encoder_litert_gpu_fp16weights.tflite
PL=$PL bash scripts/lat_probes.sh                                            # -> outputs/latency_probes.csv
python scripts/lat_probes2.py
PL=$PL TAGS="ds0_50 ds1_50 ds2_50 ds3_50 dsall_50" OUT=outputs/latency_probes2.csv bash scripts/lat_probes.sh
python scripts/fit_slopes.py                                                 # -> outputs/lat_slopes.json
```

For our models we also scaled the slopes by 0.75 and took the `block_slope` entries from the second set of probes, so a
new search will not be identical to ours.

```bash
python scripts/get_coco_extra.py                                             # extra images for distillation
P=~/tinyml_work/prune                                                        # pruning snapshots
DS=1 python scripts/netadapt_lat.py 0.02
TAG=_s8000 python scripts/retrain_policy.py netadaptlat 0.85 8000 2e-5
LAMBDA=1 python scripts/distill_prompt.py $P/netadaptlatrt_0.85_s8000.pt $P/nal85_pd4k.pt 4000 1e-5
python scripts/prune_to_history.py $P/netadaptlatrt_0.85_s8000.pt $P/nal70_pruned.pt outputs/pruning/netadaptlat_history.json 9 15
LAMBDA=0 python scripts/distill_prompt.py $P/nal70_pruned.pt $P/nal70_e8k.pt 8000 2e-5
LAMBDA=1 python scripts/distill_prompt.py $P/nal70_e8k.pt $P/nal70_from85_e8k_pd4k.pt 4000 1e-5
```

## Int4 mix and fused encoders

`reproduce.sh` already builds the quantized models in `work/models`.

```bash
bash scripts/fuse_build.sh work/models/enc_g8.onnx work/models/enc_g8.onnx.scales.npz $CK int8_85      # deployed encoder
bash scripts/fuse_build.sh work/models/mix32.onnx work/models/mix32.onnx.scales.npz $CK mix85          # int4/int8 mix
```

The fused models are written to `~/tinyml_work/qsens`.

## Sensitivity and QAT

```bash
bash scripts/export_npu_encoder.sh $CK $M/nal85m_npu.onnx
python scripts/qsens.py $M/nal85m_npu.onnx $CK qsens.jsonl single             # one tensor or conv at a time
python scripts/gptq_onnx.py $M/nal85m_npu.onnx $M/nal85m_g8.onnx
WBITS=4 CLIP=mse python scripts/gptq_onnx.py $M/nal85m_npu.onnx $M/nal85m_g4.onnx
python scripts/get_coco_extra.py
python scripts/make_phone_inputs.py 512 400 ~/tinyml_work/in400.f32
WQ=4 WQ_REF=$M/nal85m_npu.onnx WQ_INIT=$M/nal85m_g4.onnx python scripts/distill_prompt.py $CK ~/tinyml_work/ckpt/nal85_qat4_2k.pt 2000 2e-5
bash scripts/post_qat.sh ~/tinyml_work/ckpt/nal85_qat4_2k.pt qat4_2k
```

## Decoder on the NPU

```bash
python scripts/export_decoder_npu.py sam_decoder_npu2.onnx none               # click / box, 2 tokens
NPTS=3 ONE=1 python scripts/export_decoder_npu.py sam_decoder_npu3.onnx none  # tracking, single mask
python scripts/eval_dec_npu.py prep 100 sam_decoder_npu2.onnx                  # inputs and fp32 reference
python scripts/eval_dec_npu.py score out.f16 npu                              # score the phone's outputs
```

## Object memory and exposure

```bash
cp $CK ~/tinyml_work/ckpt/
python scripts/objmem_test.py orig nal85                                      # -> outputs/objmem
cp ~/tinyml_work/qsens/q_fz_int8_85_bstd.onnx sam_live/app/src/main/assets/l0_nal85_npu_int8_fused.onnx
python scripts/leak_eval.py memcheck                                          # prompt variants and threshold
python scripts/leak_eval.py sim                                               # exposure simulation on DAVIS
```

## Phone measurements

The tools we used to time the encoder and decoder on the phone are not included. The measured latencies and accuracies
are in `outputs/final/npu_models.csv` and `npu_fused.csv`.
