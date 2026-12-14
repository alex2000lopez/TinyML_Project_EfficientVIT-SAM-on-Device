# Fast Segment Anything on a Smartphone

6.5940 TinyML and Efficient Deep Learning Computing (Fall 2026), final project.
Alejandro Lopez Rodriguez, Alexander Htet Kyaw, Yijiang Liu.

We compress EfficientViT-SAM L0 (latency-aware pruning, GPTQ int8 and int4 weights, quantization-aware training,
operator fusion) and run it on the Hexagon NPU of a Samsung Galaxy S25+ through ONNX Runtime QNN. **SAM Live** is an Android
privacy video recorder built on it: tap an object and it is blurred or pixelated live, and the recording stays on the phone.

| | fp32 on the phone CPU | ours (85 % pruned, int8 weights, fused, NPU) |
|---|---|---|
| encoder time | 429 ms | **9.5 ms** (45x faster) |
| encoder file | 123 MB (fp32 ONNX) | **28.3 MB** (15.9 MB with the int4/int8 mix) |
| COCO box mIoU / click best-of-3 | 78.94 / 56.06 | 78.41 / 55.20 |
| SAM Live, Redact, one object | about 1 fps | 30 fps |

COCO numbers: 400 held-out val2017 images, ground-truth prompts. Encoder times: the phone NPU model call, burst mode, runs
started at or below 38 C. The result tables are `outputs/final/npu_models.csv` and `npu_fused.csv`.

**Demo video:** https://youtube.com/shorts/Jr3ynE0vEEE

**Android app:** the source of SAM Live is in [`sam_live/`](sam_live/), and [its README](sam_live/README.md) explains how to build it. A prebuilt APK for Snapdragon 8 Elite phones is on [Google Drive](https://drive.google.com/file/d/1M8GC_pB1H9E0FsEM-lkIqxoBTYVMyt48/view?usp=sharing) (about 940 MB).

## Quick start

```bash
git clone https://github.com/alex2000lopez/TinyML_Project_EfficientVIT-SAM-on-Device.git
cd TinyML_Project_EfficientVIT-SAM-on-Device
./reproduce.sh
```

Running `./reproduce.sh` sets up the environment in `.venv`, downloads EfficientViT, the L0 checkpoint, COCO and our pruned encoder, and evaluates the original fp32 model on the 400 held-out images. It then quantizes the weights of the pruned encoder to int8 using GPTQ, keeping the linear attention operations in fp16, and evaluates the model before and after quantization. It also reproduces the quantization error comparison and builds and evaluates the int4/int8 mix. The results are saved to `results/summary.md`. On a Mac, the int8 model scores 78.42 / 55.35 (box / click), compared with 78.41 / 55.16 using the embeddings from the phone. We tested the script on a Mac (Apple Silicon), and it requires Python 3.10 (or conda), git, curl and unzip.

For a quick check on 20 images, run `N=20 ./reproduce.sh`. To use the 70% encoder instead, run `MODEL=70 ./reproduce.sh`.

Our pruned checkpoints are too large for the repository, so we host them on [Google Drive](https://drive.google.com/drive/folders/1a5p4f-FDb15f7Yi4600jZeO7RMG1w489?usp=sharing). The script skips pruning, distillation and the phone latency measurements, since these require long training runs or a Snapdragon phone. See `CODE_GUIDE.md` for how we ran these steps.

## Contents

| path | what it is |
|---|---|
| `report/` | the final report (PDF) |
| `reproduce.sh` | one command for the experiments that run without the phone |
| `scripts/` | export, pruning, quantization, fusion, evaluation and benchmark scripts (the ones that produce the results) |
| `sam_live/` | the Android app (Kotlin): tracking, effects, recording, object memory |
| `patches/` | our changes to the upstream EfficientViT code, and the commit it applies to |
| `outputs/` | result tables, the poster, and a list of layers that `reproduce.sh` needs |
| `CODE_GUIDE.md` | step by step: which script makes which model or number, in pipeline order |

## Reproducing the results

`CODE_GUIDE.md` has the commands. In short, the stages are:

| stage | scripts | produces |
|---|---|---|
| setup, baseline | `get_coco_subset.py`, `eval.py`, `patches/` | the fp32 COCO baseline |
| NPU graph | `litertpatch.py`, `export_npu_encoder.sh` | the encoder as an NPU-ready ONNX (GELU tail mask) |
| latency-aware pruning | `lat_probes.py`, `fit_slopes.py`, `netadapt_lat.py`, `retrain_policy.py` | the 85 % and 70 % encoders |
| distillation | `distill_prompt.py` | the shipped checkpoints |
| quantization | `qsens.py`, `gptq_onnx.py`, `mixed_w4.py`, `quantize_qnn_centered.py`, `snap_qdq.py` | int8 and int4/int8 QDQ models |
| fusion | `fuse_io.py`, `fuse_build.sh` | the four deployed encoders |
| phone numbers | `eval_phone_emb.py` | NPU latency, COCO from the phone's embeddings |
| object memory | `objmem_test.py`, `leak_eval.py` | object-memory and exposure results |

Not included, because they are large or licensed: model checkpoints and ONNX files, COCO and DAVIS, and the Qualcomm and
ONNX Runtime libraries (`CODE_GUIDE.md` section 0 says where to get each). The environment is `requirements.txt` (and
`requirements_litert.txt` for the LiteRT probes). Scripts run from the repository root; work files go to `~/tinyml_work`
(override with `TINYML_WORK`).

## License

Our code is released under the MIT license (`LICENSE`). The upstream EfficientViT code that `patches/` applies to is not included and
keeps its own license; so do the model weights and the vendor runtime libraries.

## Who did what

| | contribution |
|---|---|
| Alejandro Lopez Rodriguez | distillation, quantization, SAM Live app, object memory and privacy evaluation, deliverables |
| Alexander Htet Kyaw | baseline and on-device benchmarking, pruning, quantization, deliverables |
| Yijiang Liu | GPU and NPU bring-up, pruning, fusion and multithreading, SAM Live app, deliverables |
