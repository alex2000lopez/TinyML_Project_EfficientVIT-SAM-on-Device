# SAM Live (Android app)

A camera app that runs EfficientViT-SAM on the phone. Tap objects to track them and hide them (Redact), recolor them,
outline them, or keep them sharp and blur the rest (Spotlight). Recording writes the effect-processed video to
`Movies/SAMLive/` on the phone, so the raw footage never leaves the device.

## Files

| file | role |
|---|---|
| `MainActivity.kt` | camera, buttons, the per-frame loop (tracking, scheduling the encoder and the decoder threads) |
| `SamPipeline.kt` | model loading and the encoder / decoder calls (ONNX Runtime QNN on the NPU, LiteRT on the GPU, CPU fallback) |
| `Effects.kt` | blur, pixelate, recolor, spotlight |
| `MaskOverlayView.kt` | draws masks and handles taps |
| `Recorder.kt` | H.264 recording with camera timestamps |
| `ObjectMemory.kt` | fingerprints, search and verification used to re-find an object that left the view |

The model switch lists the original fp32 CPU model next to the compressed models, and shows the frame rate and the time of
each stage (preprocessing, encoder, decoder) on screen.

## Building

Not included in the repository, because they are large or licensed:
- the ONNX Runtime QNN AAR (`onnxruntime-android-qnn` 1.29.0) as `android/ort_qnn/ort_qnn.aar` and the Qualcomm QNN runtime
  (`qnn-runtime` 2.42.0, Hexagon V79 libraries) as `android/qnn_rt/qnn.aar`;
- the encoder and decoder models, which `CODE_GUIDE.md` shows how to build. Put the `.onnx` / `.tflite` files in
  `app/src/main/assets/` under the names used in `MainActivity.kt`. The default is `l0_nal85_npu_int8_fused.onnx`.

Then `./gradlew assembleDebug` and install the APK on a Snapdragon 8 Elite phone (we used a Galaxy S25+). The first start compiles the
NPU graph, which takes about 12 s; later starts use the cache.
