package com.tinyml.samlive

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import android.util.Size
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Live camera + tap to segment, up to [MAX_TRACKS] objects at once. Every analysed camera frame is re-encoded once (GPU) and decoded once per
 * selected object (CPU); each object is tracked by prompting the next frame with a box around its previous mask. Tap an object to add it,
 * tap a selected object to drop it. Before the first tap nothing is computed.
 *
 * Three stages run in parallel on consecutive frames (the GPU encodes frame N+1 while the CPU decodes frame N):
 *   camera thread: rotate/resize/normalise  ->  encoder thread (GPU)  ->  decoder thread (CPU) + mask drawing
 * Two input and two embedding buffers circulate between the stages, which also gives back-pressure (frames are dropped, never queued).
 */
class MainActivity : AppCompatActivity() {

    /** one selected object: the box around its previous mask prompts the next frame (all coordinates in the 512 px encoder frame) */
    private class Track(val id: Int) {
        var box: FloatArray? = null
        var area = 0f
        var frames = 0                                   // box-prompted frames so far
        val ref = FloatArray(2)                          // size of its box on the first tracked frame: locks the prompt box size
        var prevCenter: FloatArray? = null
        var lastDec = 0L                                 // decode frame counter value at its last box-prompted decode
        val mask = FloatArray(256 * 256)                 // logits of the latest mask (for drawing and for "did the user tap this object?")
        var score = 0f
        var born = false                                 // created from a tap during the current frame
        // object memory (Memory toggle): fingerprint bank, and the "held" state after the tracker lost the object
        val bank = ArrayList<FloatArray>()
        var sinceFp = 0                                  // tracked frames since the last fingerprint refresh
        var held = false                                 // tracking lost: [mask] is the last good mask, moved by the camera motion
        var heldAge = 0                                  // frames since it was lost
        var heldVisible = true                           // the held region is still drawn (inside the frame and younger than HELD_MAX)
        val neg = ArrayList<FloatArray>()                // look-alikes: fingerprints of masks the memory re-attached to that failed the re-check
        var probation = false                            // re-attached by the memory, not yet re-checked
        var backup: FloatArray? = null                   // held region (and its age) before that re-attach, restored if the re-check fails
        var backupAge = 0
    }

    /** the masks of the latest frame, kept for photos taken at full resolution */
    private class Snapshot(val masks: List<FloatArray>, val hues: FloatArray, val mw: Int, val mh: Int, val mode: Int, val held: BooleanArray)

    private lateinit var previewView: PreviewView
    private lateinit var overlay: MaskOverlayView
    private lateinit var status: TextView

    private val camExec = Executors.newSingleThreadExecutor()
    private val encExec = Executors.newSingleThreadExecutor()
    private val decExec = Executors.newSingleThreadExecutor()
    private val photoExec = Executors.newSingleThreadExecutor()
    private val trackExec = Executors.newSingleThreadExecutor()
    /** motion estimation (10-14 ms of block matching) runs here, in parallel with the NPU encoder, instead of on the camera thread before it;
     *  single thread: it keeps the previous frame's grids, so frames stay in order. Only the decoder stage needs its result. */
    private val shiftExec = Executors.newSingleThreadExecutor()
    private var pipeline: SamPipeline? = null
    private var imageCapture: ImageCapture? = null
    @Volatile private var ready = false
    private val pendingTaps = ConcurrentLinkedQueue<FloatArray>()      // (u, v) in 0..1 of the camera frame, from the UI thread
    @Volatile private var clearRequested = false
    @Volatile private var active = false                              // at least one object selected: only then is any frame processed
    private val tracks = ArrayList<Track>()                            // decoder thread only
    private var nextTrackId = 0
    @Volatile private var snapshot: Snapshot? = null

    /** one frame's encoder input: normalized floats, or RGBA bytes for a fused NPU encoder (normalization inside the model) */
    private class InBuf {
        val f = FloatArray(3 * SIZE * SIZE)
        val px = IntArray(SIZE * SIZE)
        val b: java.nio.ByteBuffer = java.nio.ByteBuffer.allocateDirect(4 * SIZE * SIZE).order(java.nio.ByteOrder.BIG_ENDIAN)
        var isPixels = false
    }
    private val inputPool = ArrayBlockingQueue<InBuf>(2).apply { repeat(2) { add(InBuf()) } }
    private val embPool = ArrayBlockingQueue<FloatArray>(2).apply { repeat(2) { add(FloatArray(256 * 64 * 64)) } }

    private var headline = ""
    private var backend = "GPU"
    private var threads = 8
    private var selfTestErr = 0f
    @Volatile private var modelIdx = 0
    @Volatile private var effectMode = 0                    // 0 outline, 1 recolor, 2 redact, 3 spotlight (see Effects)
    @Volatile private var hue = 200f
    private val modeNames = listOf("Outline", "Recolor", "Redact", "Spotlight")
    @Volatile private var recording: Recording? = null
    @Volatile private var memoryOn = false
    @Volatile private var memThr = MEM_VER_THR
    @Volatile private var memTokens = MEM_TOKENS
    @Volatile private var memPeaks = MEM_PEAKS
    @Volatile private var memEvery = MEM_EVERY
    private var forceLoseAt = 0
    private var sumMem = 0f

    /** (display name, asset) - the pruned ones are the NetAdapt / evolutionary 60%-MAC models retrained by distillation */
    private val models = listOf(
        "Original L0 (34.8 GMAC)" to "l0_encoder_litert_gpu_fp16weights.tflite",
        "NetAdapt 60% (20.9 GMAC)" to "l0_netadapt06_fp16w.tflite",
        "Evolutionary 60% (20.9 GMAC)" to "l0_evo06_fp16w.tflite",
        "Latency-aware 85% (28.6 ms GPU)" to "l0_nal85_fp16w.tflite",
        "Latency-aware 70% (23.3 ms GPU)" to "l0_nal70_fp16w.tflite",
        "Original on the NPU (10.6 ms)" to "l0_orig_npu.onnx",
        "Latency-aware 85% on the NPU (9.3 ms, mask-distilled)" to "l0_nal85_npu.onnx",
        "70% on the NPU, int8 GPTQ, pre/post-processing fused (24 MB)" to "l0_nal70_npu_int8_fused.onnx",
        "85% on the NPU, int8 GPTQ, pre/post-processing fused (28 MB)" to "l0_nal85_npu_int8_fused.onnx",
        "85% on the NPU, int4/int8 mixed weights, fused (16 MB)" to "l0_nal85_npu_w4mix_fused.onnx",
        "70% on the NPU, int4/int8 mixed weights, fused (13 MB)" to "l0_nal70_npu_w4mix_fused.onnx",
        "Original L0 fp32 on the CPU (ORT, 6 threads, 123 MB; decoder on the NPU)" to "sam_l0_fp32" + SamPipeline.CPU_SUFFIX)
    private var sumPre = 0f; private var sumEnc = 0f; private var sumDec = 0f; private var sumLat = 0f; private var nFrames = 0; private var statStart = 0L
    private var lastDone = 0L
    private var emaPeriodMs = 0f

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else status.text = "camera permission denied"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        previewView = findViewById(R.id.previewView)
        previewView.scaleType = PreviewView.ScaleType.FIT_CENTER
        overlay = findViewById(R.id.overlay)
        status = findViewById(R.id.status)
        // edge-to-edge: keep the status text and the buttons clear of the system status bar, camera cutout and navigation bar
        val bottomBar = findViewById<android.view.View>(R.id.bottomBar)
        val pad = (10 * resources.displayMetrics.density).toInt()
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.root)) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            status.setPadding(pad, bars.top + pad, pad, pad)
            bottomBar.setPadding(pad, pad, pad, bars.bottom + pad)
            insets
        }
        overlay.onTap = { u, v -> pendingTaps.add(floatArrayOf(u, v)); active = true }
        findViewById<Button>(R.id.clearButton).setOnClickListener {
            clearRequested = true; active = false; pendingTaps.clear(); snapshot = null; overlay.clear(); status.text = headline
        }
        findViewById<Button>(R.id.photoButton).setOnClickListener { takePhoto() }
        findViewById<Button>(R.id.recButton).setOnClickListener { toggleRecording() }
        memoryOn = intent.getBooleanExtra("mem", false); memThr = intent.getFloatExtra("memthr", MEM_VER_THR); memTokens = intent.getIntExtra("memtokens", MEM_TOKENS); memPeaks = intent.getIntExtra("mempeaks", MEM_PEAKS); memEvery = intent.getIntExtra("memevery", MEM_EVERY).coerceAtLeast(1); forceLoseAt = intent.getIntExtra("forcelose", 0)
        findViewById<Button>(R.id.memButton).apply {
            text = if (memoryOn) "Memory on" else "Memory off"
            setOnClickListener { memoryOn = !memoryOn; text = if (memoryOn) "Memory on" else "Memory off" }
        }

        // load the models off the UI thread; the encoder must be created and used on the same (encoder) thread
        modelIdx = intent.getIntExtra("model", DEFAULT_MODEL).coerceIn(0, models.size - 1)
        findViewById<Button>(R.id.modeButton).setOnClickListener { b ->
            effectMode = (effectMode + 1) % modeNames.size
            (b as Button).text = modeNames[effectMode]
            if (effectMode == 0) overlay.setComposite(null)
            updateHeadline(); status.text = headline
        }
        findViewById<Button>(R.id.colorButton).setOnClickListener { hue = kotlin.random.Random.nextFloat() * 360f }
        findViewById<Button>(R.id.modelButton).setOnClickListener { switchModel((modelIdx + 1) % models.size) }
        encExec.execute {
            try {
                val p = SamPipeline(applicationContext); p.cpuThreads = intent.getIntExtra("cputhreads", 6); if (intent.hasExtra("xnn")) p.xnnFlags = intent.getIntExtra("xnn", 0); maxDec = intent.getIntExtra("cap", MAX_DEC_PER_FRAME); oldPre = intent.getBooleanExtra("oldpre", false); asyncShift = intent.getBooleanExtra("asyncshift", true)
                val testEmb = FloatArray(256 * 64 * 64)
                backend = p.loadEncoder(models[0].second)
                selfTestErr = p.selfTest(testEmb)                 // the stored PyTorch reference is the original model's embedding
                Log.i(TAG, "SELFTEST relative embedding error vs PyTorch: $selfTestErr")
                if (modelIdx != 0) backend = p.loadEncoder(models[modelIdx].second)
                decExec.execute {
                    try {
                        threads = p.tuneDecoder(testEmb)
                        if (intent.getBooleanExtra("npudec", true)) try {      // decoders on the NPU (5 ms vs ~25 ms on the CPU); CPU ones stay loaded as fallback
                            p.loadNpuDecoders(); p.setEmbedding(testEmb)
                            val ref = p.decode(testEmb, 256f, 256f); Log.i(TAG, "NPU decoder ready, test decode %.1f ms".format(ref.decMs))
                            // NPU decode is ~10 ms/object: decode every tracked object each frame (3 objects: 28.5 fps) unless the "cap" extra says otherwise
                            if (!intent.hasExtra("cap")) maxDec = MAX_DEC_PER_FRAME_NPU
                        } catch (e: Throwable) { Log.e(TAG, "NPU decoder failed, staying on CPU", e) }
                        pipeline = p
                        updateHeadline()
                        ready = true
                        if (intent.getBooleanExtra("autotap", false)) { pendingTaps.add(floatArrayOf(0.5f, 0.5f)); active = true }
                        val nTaps = intent.getIntExtra("taps", 0)
                        if (nTaps > 0) { val pts = listOf(floatArrayOf(0.5f, 0.5f), floatArrayOf(0.25f, 0.4f), floatArrayOf(0.75f, 0.4f), floatArrayOf(0.5f, 0.8f)); for (i in 0 until nTaps.coerceAtMost(4)) pendingTaps.add(pts[i]); active = true }
                        runOnUiThread { status.text = headline }
                        val recSec = intent.getIntExtra("recsec", 0)          // automated tests: record for N seconds, starting 2 s after the first frame
                        if (recSec > 0) runOnUiThread { previewView.postDelayed({ if (recording == null) toggleRecording() }, 2000)
                            previewView.postDelayed({ if (recording != null) toggleRecording() }, 2000L + 1000L * recSec) }
                    } catch (e: Throwable) { fail("decoder load failed", e) }
                }
            } catch (e: Throwable) { fail("model load failed", e) }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else askCamera.launch(Manifest.permission.CAMERA)
    }

    private fun updateHeadline() {
        headline = "%s | %s | encoder %s | decoder %d thr".format(modeNames[effectMode], models[modelIdx].first, backend, threads)
    }

    /** reload the encoder with another model (the GPU program compile takes a few seconds) */
    private fun switchModel(idx: Int) {
        val p = pipeline ?: return
        ready = false; modelIdx = idx
        runOnUiThread { status.text = "loading ${models[idx].first} ..." }
        encExec.execute {
            try {
                backend = p.loadEncoder(models[idx].second); updateHeadline(); lastDone = 0L; emaPeriodMs = 0f; ready = true
                runOnUiThread { status.text = headline }
            } catch (e: Throwable) { fail("model switch failed", e) }
        }
    }

    private fun fail(msg: String, e: Throwable) {
        Log.e(TAG, msg, e); runOnUiThread { status.text = "$msg: ${e.message}" }
    }

    @androidx.annotation.OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val ratio = AspectRatioStrategy(AspectRatio.RATIO_4_3, AspectRatioStrategy.FALLBACK_RULE_AUTO)
            val preview = Preview.Builder()
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio).build())
                .build().also { it.surfaceProvider = previewView.surfaceProvider }
            val analysisB = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder().setAspectRatioStrategy(ratio)
                        .setResolutionStrategy(ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            // indoors the auto-exposure drops the camera to 15 fps (long exposures), which caps the whole app: ask for a fixed 30 fps (shorter exposure, a bit darker/noisier)
            if (intent.hasExtra("effect")) { effectMode = intent.getIntExtra("effect", 0).coerceIn(0, 3); findViewById<Button>(R.id.modeButton).text = modeNames[effectMode] }
        if (intent.getIntExtra("fps", 30) > 0) androidx.camera.camera2.interop.Camera2Interop.Extender(analysisB).setCaptureRequestOption(
                android.hardware.camera2.CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, android.util.Range(intent.getIntExtra("fps", 30), intent.getIntExtra("fps", 30)))
            val analysis = analysisB.build()
            analysis.setAnalyzer(camExec) { frame -> preprocess(frame) }
            // photos are taken at about 3 MP: the effect is re-applied to that picture with the latest masks (the 256 grid upsamples to any size)
            val capture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .setResolutionSelector(
                    ResolutionSelector.Builder().setAspectRatioStrategy(ratio)
                        .setResolutionStrategy(ResolutionStrategy(Size(2048, 1536), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                .build()
            imageCapture = capture
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis, capture)
        }, ContextCompat.getMainExecutor(this))
    }

    // ------------------------------------------------------------------ stage 1: camera thread
    /** rotate upright, resize so the long side is 512, normalise into a free input buffer */
    private fun preprocess(frame: ImageProxy) {
        if (recRequested && recording == null) {
            recRequested = false
            val r0 = frame.imageInfo.rotationDegrees
            try { recording = Recording(applicationContext, if (r0 % 180 == 0) frame.width else frame.height, if (r0 % 180 == 0) frame.height else frame.width) }
            catch (e: Throwable) { fail("could not start recording", e) }
            runOnUiThread { findViewById<Button>(R.id.recButton).text = if (recording != null) "Stop" else "Rec" }
        }
        val rec = recording
        val run = ready && active
        if (!run) { prevFine = null; prevCoarse = null }
        if (!run && rec == null) { frame.close(); return }
        val input = if (run) inputPool.poll(0, TimeUnit.MILLISECONDS) else null     // encoder still busy with the previous frame: drop this one
        if (input == null && rec == null) { frame.close(); return }
        val tStart = System.nanoTime()
        val camNs = frame.imageInfo.timestamp
        try {
            val rot = frame.imageInfo.rotationDegrees
            if (input == null) {
                // recording only (no object selected, models loading, or the encoder busy): the raw stream gets every camera frame, the
                // processed stream gets the plain frame only when nothing is being processed at all
                val src = frame.toBitmap()
                val up = if (rot == 0) src else Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(rot.toFloat()) }, true)
                if (up.width == rec!!.w && up.height == rec.h) {
                    val px = IntArray(up.width * up.height); up.getPixels(px, 0, up.width, 0, 0, up.width, up.height)
                    rec.addRaw(px, camNs)
                    if (!active) rec.addProc(px, camNs, "plain,$modelIdx,$effectMode,0,0,0,0,0,0,0", 0, 0, null, null, "")
                }
                if (up !== src) up.recycle(); src.recycle()
                return
            }
            val nowCam = System.nanoTime(); if (lastCamNs != 0L) { sumCam += (nowCam - lastCamNs) / 1e6f; camN++ }; lastCamNs = nowCam
            val src = frame.toBitmap(); val tB = System.nanoTime()
            val uw = if (rot % 180 == 0) src.width else src.height; val uh = if (rot % 180 == 0) src.height else src.width
            val s = SIZE.toFloat() / max(uw, uh)
            val w = minOf(SIZE, (uw * s).roundToInt()); val h = minOf(SIZE, (uh * s).roundToInt())
            // effect modes (and recording) redraw the full-resolution upright frame; otherwise rotate and scale in a single pass straight to the 512 px frame
            val upright = if (effectMode == 0 && !oldPre && rec == null) null else if (rot == 0) src else Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(rot.toFloat()) }, true)
            if (rec != null && upright != null && upright.width == rec.w && upright.height == rec.h) {
                val px = IntArray(upright.width * upright.height); upright.getPixels(px, 0, upright.width, 0, 0, upright.width, upright.height); rec.addRaw(px, camNs)
            }
            val img = if (oldPre) Bitmap.createScaledBitmap(upright!!, w, h, true) else Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(rot.toFloat()); postScale(w.toFloat() / uw, h.toFloat() / uh) }, true)
            if (src !== upright) src.recycle()
            val tS = System.nanoTime()
            input.isPixels = pipeline?.fusedInput == true && !oldPre
            val px = if (input.isPixels) fillPixels(img, w, h, input) else if (oldPre) fillInputOld(img, w, h, input.f) else fillInput(img, w, h, input.f)
            val tF = System.nanoTime()
            val shift = if (asyncShift) shiftExec.submit<FloatArray> { estimateShift(px, w, h) } else java.util.concurrent.CompletableFuture.completedFuture(estimateShift(px, w, h))
            val tM = System.nanoTime()
            if (++preCalls % 30 == 0) Log.i(TAG, "PRE toBitmap=%.1f rotScale=%.1f fill=%.1f shift=%.1f ms (%dx%d rot %d)".format((tB - tStart) / 1e6f, (tS - tB) / 1e6f, (tF - tS) / 1e6f, (tM - tF) / 1e6f, src.width, src.height, rot))
            img.recycle()
            val keep = if (oldPre && effectMode == 0) { upright?.recycle(); null } else upright
            val preMs = (System.nanoTime() - tStart) / 1e6f
            encExec.execute { encodeStage(input, w, h, preMs, tStart, keep, shift, camNs) }
        } catch (e: Throwable) {
            if (input != null) inputPool.offer(input); fail("preprocess failed", e)
        } finally {
            frame.close()
        }
    }

    // ------------------------------------------------------------------ stage 2: encoder thread
    /** GPU encoder + LayerNorm2d */
    private fun encodeStage(input: InBuf, w: Int, h: Int, preMs: Float, tStart: Long, keep: Bitmap?, shift: java.util.concurrent.Future<FloatArray>, camNs: Long) {
        val emb = embPool.take()
        try {
            val p = pipeline!!
            if (input.isPixels != p.fusedInput) { inputPool.put(input); embPool.put(emb); keep?.recycle(); return }   // model switched mid-frame
            val encMs = if (input.isPixels) p.encodePixels(input.b, emb) else p.encode(input.f, emb)
            inputPool.put(input)
            decExec.execute { decodeStage(emb, w, h, preMs, encMs, tStart, keep, shift, camNs) }
        } catch (e: Throwable) {
            inputPool.offer(input); embPool.offer(emb); keep?.recycle(); fail("encode failed", e)
        }
    }

    // ------------------------------------------------------------------ stage 3: decoder thread
    /** new taps (click prompt) and every tracked object (box prompt), then the effect */
    private fun decodeStage(emb: FloatArray, w: Int, h: Int, preMs: Float, encMs: Float, tStart: Long, frameBmp: Bitmap?, shiftF: java.util.concurrent.Future<FloatArray>, camNs: Long) {
        val shift = try { shiftF.get() } catch (e: Exception) { floatArrayOf(0f, 0f) }
        val tDecStart = System.nanoTime()
        try {
            val p = pipeline!!; p.setEmbedding(emb)
            val mw = w / 2; val mh = h / 2                 // the mask grid is 256 for the 1024 frame, i.e. half the 512 frame
            if (clearRequested) { tracks.clear(); clearRequested = false }
            var decMs = 0f; var note = ""
            for (t in tracks) t.born = false

            // 1. new taps. A tap inside an already selected object drops it; otherwise a click prompt starts a new track
            while (true) {
                val t = pendingTaps.poll() ?: break
                val gx = (t[0] * mw).toInt().coerceIn(0, mw - 1); val gy = (t[1] * mh).toInt().coerceIn(0, mh - 1)
                val hit = tracks.firstOrNull { it.mask[gy * 256 + gx] > 0f }
                if (hit != null) { tracks.remove(hit); if (!hit.held) continue }    // tapping a held (lost) region re-selects the object there
                if (tracks.size >= MAX_TRACKS) { note = "  | max $MAX_TRACKS objects"; continue }
                val res = p.decode(emb, t[0] * w, t[1] * h); decMs += res.decMs
                // best-scoring of the three multimask outputs, skipping scene-sized masks (over 40% of the frame) when a nearly as good smaller one
                // exists: tapping a phone on a table should not return "the table"
                var bestScore = res.scores[1]
                for (k in 2..3) if (res.scores[k] > bestScore) bestScore = res.scores[k]
                var best = -1; var chosen = -1f
                for (k in 1..3) {
                    val tooBig = maskArea(res.masks, k * 256 * 256, mw, mh) > 0.4f * mw * mh
                    if (res.scores[k] >= 0.8f * bestScore && !tooBig && res.scores[k] > chosen) { chosen = res.scores[k]; best = k }
                }
                if (best < 0) { best = 1; for (k in 2..3) if (res.scores[k] > res.scores[best]) best = k }
                val tr = Track(nextTrackId++); tr.born = true; tr.score = res.scores[best]
                System.arraycopy(res.masks, best * 256 * 256, tr.mask, 0, 256 * 256)
                val bb = maskBox(tr.mask, 0, mw, mh)
                if (bb == null) { note = "  | nothing found there"; continue }
                tr.area = bb[4]; nextBox(tr, bb, w, h); tracks.add(tr)
            }

            // 2. every tracked object: a box around its previous mask prompts this frame. The prompts are prepared first, then the decodes run on
            //    two decoder instances in parallel (every second object on the helper thread), then the results are applied in order.
            class Job(val tr: Track, val sbox: FloatArray, val px: Float, val py: Float) { var res: SamPipeline.Result? = null }
            val jobs = ArrayList<Job>()
            val iter = tracks.iterator()
            while (iter.hasNext()) {
                val tr = iter.next(); if (tr.born || tr.held) continue
                val box = tr.box ?: continue
                val core = maskCore(tr.mask, mw, mh) ?: run { iter.remove(); note = "  | LOST object ${tr.id}: tap it again"; null } ?: continue
                // the scene moved by [shift] since the frame the box and the point came from
                val sbox = floatArrayOf((box[0] + shift[0]).coerceIn(0f, w - 8f), (box[1] + shift[1]).coerceIn(0f, h - 8f), (box[2] + shift[0]).coerceIn(8f, w.toFloat()), (box[3] + shift[1]).coerceIn(8f, h.toFloat()))
                jobs.add(Job(tr, sbox, (core[0] + shift[0]).coerceIn(sbox[0], sbox[2]), (core[1] + shift[1]).coerceIn(sbox[1], sbox[3])))
            }
            // at most MAX_DEC_PER_FRAME objects are decoded per frame (the ones decoded longest ago); the others keep their last mask and box, moved by the camera shift
            val tMem0 = System.nanoTime()
            heldStep(shift, mw, mh)                         // memory: move / grow / expire the held regions (cheap)
            var memMs = (System.nanoTime() - tMem0) / 1e6f
            if (jobs.size > maxDec) {
                val skipped = jobs.sortedBy { it.tr.lastDec }.drop(maxDec)
                val dx = Math.round(shift[0] / 2f); val dy = Math.round(shift[1] / 2f)
                for (j in skipped) {
                    jobs.remove(j); shiftMask(j.tr.mask, dx, dy, mw, mh)
                    j.tr.box?.let { b -> j.tr.box = floatArrayOf((b[0] + shift[0]).coerceIn(0f, w - 8f), (b[1] + shift[1]).coerceIn(0f, h - 8f), (b[2] + shift[0]).coerceIn(8f, w.toFloat()), (b[3] + shift[1]).coerceIn(8f, h.toFloat())) }
                }
            }
            decFrame++; for (j in jobs) j.tr.lastDec = decFrame; sumJobs += jobs.size
            if (jobs.isNotEmpty()) {
                val tDec = System.nanoTime(); val two = p.trackWorkers >= 2 && jobs.size >= 2
                fun runJob(j: Job, worker: Int) { j.res = p.decodeBoxPoint(emb, j.sbox[0], j.sbox[1], j.sbox[2], j.sbox[3], j.px, j.py, worker) }
                if (two) {
                    val helper = trackExec.submit { for (i in 1 until jobs.size step 2) runJob(jobs[i], 1) }
                    for (i in 0 until jobs.size step 2) runJob(jobs[i], 0)
                    helper.get()
                } else for (j in jobs) runJob(j, 0)
                decMs += (System.nanoTime() - tDec) / 1e6f
            }
            for (j in jobs) {
                val tr = j.tr; val res = j.res ?: continue
                tr.frames++
                val bb = maskBox(res.masks, 0, mw, mh); val score = res.scores[0]
                // the first box-prompted frame is accepted whatever its size (it re-baselines the area); later ones must stay plausible
                val jump = tr.frames > 1 && bb != null && (bb[4] > 4f * tr.area || bb[4] < 0.2f * tr.area)
                Log.i(TAG, "TRACK id=${tr.id} frame=${tr.frames} score=%.2f area=%.0f prevArea=%.0f".format(score, bb?.get(4) ?: 0f, tr.area))
                val forced = forceLoseAt > 0 && tr.id == 0 && tr.frames == forceLoseAt     // benchmark extra "forcelose": lose object 0 at that frame
                if (bb == null || score < 0.4f || jump || forced) {
                    // lost. With the memory on, keep the previous (good) mask, moved by the camera shift, as a held region and search for the object
                    if (memoryOn) {                         // held even without a fingerprint yet (fail-safe); the search needs one
                        tr.held = true; tr.heldAge = 0; tr.heldVisible = true
                        shiftMask(tr.mask, Math.round(shift[0] / 2f), Math.round(shift[1] / 2f), mw, mh)
                        note = "  | lost object ${tr.id}: holding its region, searching"
                    } else { tracks.remove(tr); note = "  | LOST object ${tr.id}: tap it again" }
                    continue
                }
                System.arraycopy(res.masks, 0, tr.mask, 0, 256 * 256); tr.score = score
                tr.area = bb[4]; nextBox(tr, bb, w, h)
            }
            // memory: refresh fingerprints of well-tracked objects, then search for (at most) one lost object
            if (memoryOn) { val t0 = System.nanoTime(); memoryStep(emb, p, w, h, mw, mh)?.let { note = it }; memMs += (System.nanoTime() - t0) / 1e6f }
            active = tracks.isNotEmpty() || pendingTaps.isNotEmpty()

            // 3. draw
            val tPost = System.nanoTime()
            // held regions are drawn in every mode except Spotlight: there the masks are what stays visible, so a lost object is
            // simply blurred with the rest (already the safe side)
            val shown = tracks.filter { !it.held || (it.heldVisible && effectMode != Effects.SPOTLIGHT) }
            val masks = shown.map { it.mask }
            val hues = FloatArray(max(shown.size, 1)) { (hue + 75f * (shown.getOrNull(it)?.id ?: 0)) % 360f }
            val heldFlags = BooleanArray(shown.size) { shown[it].held }     // drawn lighter, with a dashed "last seen here" outline
            snapshot = if (shown.isEmpty()) null else Snapshot(masks.map { it.copyOf() }, hues, mw, mh, effectMode, heldFlags)
            overlay.setFrameSize(w, h)
            var comp: Bitmap? = null
            if (shown.isEmpty()) { overlay.setMask(null); overlay.setComposite(null) }
            else if (effectMode != 0 && frameBmp != null) { comp = Effects.render(frameBmp, masks, hues, mw, mh, effectMode, heldFlags); overlay.setComposite(comp) }
            else { overlay.setComposite(null); overlay.setMask(Effects.outlineOverlay(masks, mw, mh, heldFlags)) }
            val rec = recording
            if (rec != null && frameBmp != null && frameBmp.width == rec.w && frameBmp.height == rec.h) {
                val out = comp ?: if (shown.isEmpty()) frameBmp else Effects.render(frameBmp, masks, hues, mw, mh, Effects.OUTLINE, heldFlags)
                val px = IntArray(out.width * out.height); out.getPixels(px, 0, out.width, 0, 0, out.width, out.height)
                val trackedM = tracks.filter { !it.held }.map { it.mask }; val heldM = tracks.filter { it.held && it.heldVisible }.map { it.mask }
                val states = tracks.joinToString(";") { "${it.id}:${if (it.held) "H" + it.heldAge + (if (it.heldVisible) "v" else "") else "T"}" }
                rec.addProc(px, camNs, "proc,$modelIdx,$effectMode,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d".format(preMs, encMs, decMs, memMs, (System.nanoTime() - tStart) / 1e6f, trackedM.size, heldM.size),
                    mw, mh, Recording.packUnion(trackedM, mw, mh), Recording.packUnion(heldM, mw, mh), states)
            }

            val now = System.nanoTime()
            val postMs = (now - tPost) / 1e6f; val latency = (now - tStart) / 1e6f
            if (lastDone != 0L) { val period = (now - lastDone) / 1e6f; emaPeriodMs = if (emaPeriodMs == 0f) period else 0.9f * emaPeriodMs + 0.1f * period }
            lastDone = now
            if (statStart == 0L) statStart = now
            sumMem += memMs; sumDecTot += (System.nanoTime() - tDecStart) / 1e6f; sumPre += preMs; sumEnc += encMs; sumDec += decMs; sumLat += latency; nFrames++
            if (now - statStart > 1_000_000_000L) {       // one averaged line per second for benchmarking over adb
                Log.i(TAG, "STATS model=%s objects=%d held=%d frames=%d pre=%.1f enc=%.1f dec=%.1f mem=%.2f latency=%.1f fps=%.1f decThread=%.1f jobs=%.2f camDt=%.1f rec=%s memory=%s".format(
                    models[modelIdx].first, tracks.size, tracks.count { it.held }, nFrames, sumPre / nFrames, sumEnc / nFrames, sumDec / nFrames, sumMem / nFrames, sumLat / nFrames, nFrames * 1e9f / (now - statStart), sumDecTot / nFrames, sumJobs.toFloat() / nFrames, if (camN > 0) sumCam / camN else 0f, recording != null, memoryOn))
                sumMem = 0f; sumDecTot = 0f; sumJobs = 0; sumCam = 0f; camN = 0; sumPre = 0f; sumEnc = 0f; sumDec = 0f; sumLat = 0f; nFrames = 0; statStart = now
            }
            val line = "%s%s\nobjects %d | pre %.0f | enc %.0f | dec %.0f | %spost %.0f ms | latency %.0f ms | %.1f fps".format(
                if (recording != null) "\u25CF REC  " else "", headline, tracks.size, preMs, encMs, decMs, if (memoryOn) "mem %.1f | ".format(memMs) else "", postMs, latency, if (emaPeriodMs > 0) 1000f / emaPeriodMs else 0f) + note
            runOnUiThread { if (active || note.isNotEmpty()) status.text = line }
        } catch (e: Throwable) {
            fail("decode failed", e)
        } finally {
            frameBmp?.recycle(); embPool.put(emb)
        }
    }

    /** next prompt box for a track: the mask's bounding box, with its size locked to 1.15x of the size it had on the first box-prompted frame
     *  (without the lock each slightly too big mask makes a bigger box and the mask slowly swallows the background: measured on still images by
     *  scripts/track_drift_test.py), a small 3% pad, and shifted by the object's motion since the last frame */
    private fun nextBox(tr: Track, bb: FloatArray, w: Int, h: Int) {
        var bw = bb[2] - bb[0]; var bh = bb[3] - bb[1]
        val cx = (bb[0] + bb[2]) / 2; val cy = (bb[1] + bb[3]) / 2
        if (tr.frames == 1 || tr.ref[0] == 0f) { if (tr.frames >= 1) { tr.ref[0] = bw; tr.ref[1] = bh } }
        if (tr.ref[0] > 0f) { bw = minOf(bw, tr.ref[0] * 1.15f); bh = minOf(bh, tr.ref[1] * 1.15f) }
        val vx = 0f; val vy = 0f                       // camera motion is compensated by the measured global shift (estimateShift)
        tr.prevCenter = floatArrayOf(cx, cy)
        val padX = 0.03f * bw + 4f; val padY = 0.03f * bh + 4f
        tr.box = floatArrayOf((cx + vx - bw / 2 - padX).coerceAtLeast(0f), (cy + vy - bh / 2 - padY).coerceAtLeast(0f),
                              (cx + vx + bw / 2 + padX).coerceAtMost(w.toFloat()), (cy + vy + bh / 2 + padY).coerceAtMost(h.toFloat()))
    }

    // ------------------------------------------------------------------ object memory (decoder thread)
    private val memMean = FloatArray(256); private val memW = FloatArray(64 * 64); private val memSm = FloatArray(64 * 64); private val memNrm = FloatArray(64 * 64); private val memSmNeg = FloatArray(64 * 64)
    private val memDots = Array(MEM_BANK) { FloatArray(64 * 64) }
    private var memRR = 0; private var memFrame = 0L

    /** held (lost) objects: follow the camera motion, grow by one cell every few frames (the object may have moved), stop drawing after
     *  HELD_MAX frames or when the region left the frame, give up the search after SEARCH_MAX frames */
    private fun heldStep(shift: FloatArray, mw: Int, mh: Int) {
        val dx = Math.round(shift[0] / 2f); val dy = Math.round(shift[1] / 2f)
        val it = tracks.iterator()
        while (it.hasNext()) {
            val tr = it.next(); if (!tr.held) continue
            if (!memoryOn) { it.remove(); continue }
            tr.heldAge++
            shiftMask(tr.mask, dx, dy, mw, mh)
            if (tr.heldAge % HELD_GROW_EVERY == 0 && tr.heldAge <= HELD_GROW_EVERY * HELD_GROW_MAX) ObjectMemory.dilate(tr.mask, mw, mh)
            if (tr.heldAge > HELD_MAX || maskArea(tr.mask, 0, mw, mh) < 20) tr.heldVisible = false
            if (tr.heldAge > SEARCH_MAX) it.remove()
        }
    }

    /** refresh the fingerprints of confidently tracked objects (every MEM_REFRESH frames), then search for one held object (round robin):
     *  similarity peaks -> click prompt -> verify the returned mask's fingerprint against the bank -> re-attach above [memThr] */
    private fun memoryStep(emb: FloatArray, p: SamPipeline, w: Int, h: Int, mw: Int, mh: Int): String? {
        val wc = (w + 7) / 8; val hc = (h + 7) / 8
        var meanDone = false
        fun mean() { if (!meanDone) { ObjectMemory.frameMean(emb, wc, hc, memMean); meanDone = true } }
        for (tr in tracks) {
            if (tr.held) continue
            val due = tr.born || tr.bank.isEmpty() || ++tr.sinceFp >= MEM_REFRESH
            if (!due) continue
            val check = tr.bank.isNotEmpty()           // drift check on every due frame, whatever the decoder score
            if (!check && tr.score < MEM_FP_MIN_SCORE) continue
            mean(); val tot = ObjectMemory.cellWeights(tr.mask, mw, mh, memW)
            val fp = ObjectMemory.fingerprint(emb, memMean, memW, tot) ?: continue
            if (check) {
                val c = ObjectMemory.bestCos(fp, tr.bank)
                if (tr.probation) {
                    // first check after a memory re-attach: the tracked mask must still look like the object. If not, it was a look-alike
                    // (e.g. another dark object on a white desk): remember it, go back to the held region and keep searching
                    tr.probation = false; tr.sinceFp = 0
                    if (c < MEM_PROBATION) {
                        tr.neg.add(fp); if (tr.neg.size > MEM_NEG) tr.neg.removeAt(0)
                        tr.backup?.let { System.arraycopy(it, 0, tr.mask, 0, 256 * 256) }; tr.heldAge = tr.backupAge; tr.backup = null
                        tr.held = true; tr.heldVisible = true
                        Log.i(TAG, "MEMPROBATION id=${tr.id} ver=%.4f: look-alike, holding again".format(c))
                    } else Log.i(TAG, "MEMPROBATION id=${tr.id} ver=%.4f: confirmed".format(c))
                    continue
                }
                if (c < MEM_DRIFT) {
                    // the box tracker slid off the object (e.g. it left the view and the mask stayed on the table edge, then on a
                    // neighbour) without its score dropping: treat it as lost, hold the region and search with the clean bank
                    tr.held = true; tr.heldAge = 0; tr.heldVisible = true; tr.sinceFp = 0
                    Log.i(TAG, "MEMDRIFT id=${tr.id} ver=%.4f: holding".format(c)); continue
                }
                tr.sinceFp = 0                         // checked: next check / refresh in MEM_REFRESH frames
                // only confident masks of a fully visible object refresh the bank (a mask at the frame border mixes in its surroundings)
                if (tr.score < MEM_FP_MIN_SCORE || ObjectMemory.touchesBorder(tr.mask, mw, mh)) continue
                Log.i(TAG, "MEMPOS id=${tr.id} ver=%.4f".format(c))   // present-and-tracked score distribution
            }
            tr.bank.add(fp); if (tr.bank.size > MEM_BANK) tr.bank.removeAt(0); tr.sinceFp = 0
        }
        val lost = tracks.filter { it.held && it.bank.isNotEmpty() }
        if (lost.isEmpty() || ++memFrame % memEvery != 0L) return null
        val tr = lost[(memRR++) % lost.size]
        mean(); ObjectMemory.simMap(emb, memMean, tr.bank, wc, hc, memSm, memNrm, memDots)
        if (tr.neg.isNotEmpty()) {                        // cells closer to a known look-alike than to the object are not searched
            ObjectMemory.simMap(emb, memMean, tr.neg, wc, hc, memSmNeg, memNrm, memDots)
            for (q in 0 until 64 * 64) if (memSmNeg[q] >= memSm[q]) memSm[q] = -1f
        }
        val pk = FloatArray(1); val cells = ObjectMemory.peaks(memSm, wc, hc, memPeaks, pk)
        if (cells.isEmpty()) return null
        val pts = FloatArray(cells.size); for (q in 0 until cells.size / 2) { pts[2 * q] = cells[2 * q + 1] * 8f + 4f; pts[2 * q + 1] = cells[2 * q] * 8f + 4f }
        val res = p.decodePoints(emb, pts, memTokens)
        var k = 0; if (res.scores.size >= 4) { k = 1; for (q in 2..3) if (res.scores[q] > res.scores[k]) k = q }
        val m = res.masks.copyOfRange(k * 65536, (k + 1) * 65536)
        val bb = maskBox(m, 0, mw, mh)
        val fp = if (bb != null) ObjectMemory.fingerprint(emb, memMean, memW, ObjectMemory.cellWeights(m, mw, mh, memW)) else null
        val ver = if (fp != null) ObjectMemory.bestCos(fp, tr.bank) else -1f
        val areaOk = bb != null && bb[4] <= 0.4f * mw * mh && bb[4] < 5f * tr.area && bb[4] > 0.2f * tr.area
        val vNeg = if (fp != null && tr.neg.isNotEmpty()) ObjectMemory.bestCos(fp, tr.neg) else -1f
        val ok = ver >= memThr && vNeg < ver && areaOk
        Log.i(TAG, "MEMSEARCH id=${tr.id} age=${tr.heldAge} peak=%.4f ver=%.4f neg=%.4f areaRatio=%.2f accept=$ok".format(pk[0], ver, vNeg, (bb?.get(4) ?: 0f) / max(tr.area, 1f)))
        if (!ok) return null
        tr.backup = tr.mask.copyOf(); tr.backupAge = tr.heldAge; tr.probation = true
        System.arraycopy(m, 0, tr.mask, 0, 256 * 256)
        tr.held = false; tr.heldAge = 0; tr.heldVisible = true; tr.frames = 0; tr.ref[0] = 0f; tr.ref[1] = 0f; tr.score = res.scores[k]; tr.sinceFp = 0
        tr.area = bb!![4]; nextBox(tr, bb, w, h)
        return "  | object ${tr.id} found again by the memory (score %.2f)".format(ver)
    }

    // ------------------------------------------------------------------ recording
    @Volatile private var recRequested = false
    /** Rec button: the recording starts on the next camera frame (its size sets the video size) and stops after the queued frames are written */
    private fun toggleRecording() {
        val r = recording
        if (r == null) { recRequested = true; return }
        recording = null
        findViewById<Button>(R.id.recButton).text = "Rec"
        r.stop { msg -> runOnUiThread { Toast.makeText(this, msg, Toast.LENGTH_LONG).show() } }
    }

    override fun onPause() {
        super.onPause()
        recording?.let { recording = null; it.stop { msg -> Log.i(TAG, "stopped on pause: $msg") } }
        findViewById<Button>(R.id.recButton).text = "Rec"
    }

    // ------------------------------------------------------------------ photo
    /** take a ~3 MP photo and apply the current effect to it with the latest masks, then save it to Pictures/SAMLive */
    private fun takePhoto() {
        val capture = imageCapture ?: return
        capture.takePicture(photoExec, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                try {
                    val rot = image.imageInfo.rotationDegrees
                    val raw = image.toBitmap()
                    val upright = if (rot == 0) raw else Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rot.toFloat()) }, true)
                    val snap = snapshot
                    val out = if (snap != null) Effects.render(upright, snap.masks, snap.hues, snap.mw, snap.mh, if (snap.mode == 0) Effects.OUTLINE else snap.mode, snap.held) else upright
                    val name = "SAMLive_${System.currentTimeMillis()}.jpg"
                    val values = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, name); put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/SAMLive")
                    }
                    val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    if (uri != null) contentResolver.openOutputStream(uri)?.use { out.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                    runOnUiThread { Toast.makeText(this@MainActivity, if (uri != null) "Saved ${out.width}x${out.height} to Pictures/SAMLive" else "Could not save the photo", Toast.LENGTH_SHORT).show() }
                } catch (e: Throwable) {
                    fail("photo failed", e)
                } finally {
                    image.close()
                }
            }
            override fun onError(e: ImageCaptureException) { fail("capture failed", e) }
        })
    }

    // ------------------------------------------------------------------ camera motion
    private var prevFine: IntArray? = null; private var prevCoarse: IntArray? = null; private var prevW = 0; private var prevH = 0

    /** global translation of the scene between the previous processed frame and this one, in 512 px frame coordinates (camera pan / hand shake).
     *  Coarse-to-fine block matching (SAD) on 1/6 then 1/3 scale luminance, about 3 ms. Each track's box and point are moved by this before prompting,
     *  because with 3 objects the loop runs at 9 fps and the scene moves far more between steps than any box padding could cover. */
    private fun estimateShift(px: IntArray, w: Int, h: Int): FloatArray {
        val fw = w / 3; val fh = h / 3; val gw = fw / 2; val gh = fh / 2
        val fine = IntArray(fw * fh); val coarse = IntArray(gw * gh)
        for (y in 0 until fh) for (x in 0 until fw) {
            var sum = 0
            for (j in 0 until 3) for (i in 0 until 3) { val c = px[(y * 3 + j) * w + x * 3 + i]; sum += ((c shr 16) and 255) + ((c shr 8) and 255) + (c and 255) }
            fine[y * fw + x] = sum / 27
        }
        for (y in 0 until gh) for (x in 0 until gw) coarse[y * gw + x] = (fine[2 * y * fw + 2 * x] + fine[2 * y * fw + 2 * x + 1] + fine[(2 * y + 1) * fw + 2 * x] + fine[(2 * y + 1) * fw + 2 * x + 1]) / 4
        val pf = prevFine; val pc = prevCoarse
        prevFine = fine; prevCoarse = coarse
        if (pf == null || pc == null || prevW != w || prevH != h) { prevW = w; prevH = h; return floatArrayOf(0f, 0f) }

        fun sad(cur: IntArray, prev: IntArray, cw: Int, ch: Int, dx: Int, dy: Int, m: Int): Long {      // cost of "content moved by (dx, dy)"
            var t = 0L
            for (y in m until ch - m) { val yy = y - dy; for (x in m until cw - m) { val xx = x - dx; t += kotlin.math.abs(cur[y * cw + x] - prev[yy * cw + xx]) } }
            return t
        }
        val mc = 12; var bx = 0; var by = 0; var best = sad(coarse, pc, gw, gh, 0, 0, mc); val zero = best
        for (dy in -mc..mc) for (dx in -mc..mc) { val c = sad(coarse, pc, gw, gh, dx, dy, mc); if (c < best) { best = c; bx = dx; by = dy } }
        if (best >= 0.97 * zero) return floatArrayOf(0f, 0f)                       // no clear motion (or no texture): do not guess
        val mf = 2 * mc + 2; var fx = 2 * bx; var fy = 2 * by; var fbest = Long.MAX_VALUE
        for (dy in 2 * by - 2..2 * by + 2) for (dx in 2 * bx - 2..2 * bx + 2) { val c = sad(fine, pf, fw, fh, dx, dy, mf); if (c < fbest) { fbest = c; fx = dx; fy = dy } }
        return floatArrayOf(fx * 3f, fy * 3f)
    }

    // ------------------------------------------------------------------ helpers
    private var decFrame = 0L
    private var preCalls = 0
    @Volatile private var asyncShift = true   // intent extra asyncshift=false: old synchronous motion estimate (for A/B)
    @Volatile private var maxDec = MAX_DEC_PER_FRAME; @Volatile private var oldPre = false
    private var sumDecTot = 0f; private var sumJobs = 0; private var sumCam = 0f; private var camN = 0; private var lastCamNs = 0L

    /** translate a 256-grid logit mask by (dx, dy) cells inside the frame area; vacated cells become background */
    private fun shiftMask(m: FloatArray, dx: Int, dy: Int, mw: Int, mh: Int) {
        if (dx == 0 && dy == 0) return
        val src = m.copyOf()
        for (y in 0 until mh) for (x in 0 until mw) { val sx = x - dx; val sy = y - dy; m[y * 256 + x] = if (sx in 0 until mw && sy in 0 until mh) src[sy * 256 + sx] else -10f }
    }

    /** number of pixels of one 256-grid mask (logit > 0) inside the part of the grid that covers the frame */
    private fun maskArea(m: FloatArray, base: Int, mw: Int, mh: Int): Int {
        var n = 0
        for (y in 0 until mh) for (x in 0 until mw) if (m[base + y * 256 + x] > 0f) n++
        return n
    }

    /** bounding box and area of a mask in 512 px frame coordinates (one grid cell = 2 px), or null if empty */
    private fun maskBox(m: FloatArray, base: Int, mw: Int, mh: Int): FloatArray? {
        var x0 = Int.MAX_VALUE; var y0 = Int.MAX_VALUE; var x1 = -1; var y1 = -1; var n = 0
        for (y in 0 until mh) for (x in 0 until mw) if (m[base + y * 256 + x] > 0f) {
            n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
        }
        if (n < 20) return null
        return floatArrayOf(x0 * 2f, y0 * 2f, (x1 + 1) * 2f, (y1 + 1) * 2f, n.toFloat())
    }

    /** a point inside the mask (512 px frame coordinates): the masked pixel closest to the mask's centroid */
    private fun maskCore(m: FloatArray, mw: Int, mh: Int): FloatArray? {
        var sx = 0L; var sy = 0L; var n = 0
        for (y in 0 until mh) for (x in 0 until mw) if (m[y * 256 + x] > 0f) { sx += x; sy += y; n++ }
        if (n == 0) return null
        val cx = sx.toFloat() / n; val cy = sy.toFloat() / n
        var bx = 0; var by = 0; var bd = Float.MAX_VALUE
        for (y in 0 until mh) for (x in 0 until mw) if (m[y * 256 + x] > 0f) { val d = (x - cx) * (x - cx) + (y - cy) * (y - cy); if (d < bd) { bd = d; bx = x; by = y } }
        return floatArrayOf(bx * 2f + 1f, by * 2f + 1f)
    }

    private fun fillInputOld(img: Bitmap, w: Int, h: Int, input: FloatArray): IntArray {
        val px = IntArray(w * h); img.getPixels(px, 0, w, 0, 0, w, h); java.util.Arrays.fill(input, 0f); val plane = SIZE * SIZE
        for (y in 0 until h) for (x in 0 until w) { val c = px[y * w + x]; val o = y * SIZE + x
            input[o] = (((c shr 16) and 255) - 123.675f) / 58.395f; input[plane + o] = (((c shr 8) and 255) - 116.28f) / 57.12f; input[2 * plane + o] = ((c and 255) - 103.53f) / 57.375f }
        return px
    }
    private val lutR = FloatArray(256) { (it - 123.675f) / 58.395f }; private val lutG = FloatArray(256) { (it - 116.28f) / 57.12f }; private val lutB = FloatArray(256) { (it - 103.53f) / 57.375f }

    /** CHW float input, SAM mean/std, zero padded at the bottom/right */
    /** fused encoder input: RGBA bytes of the 512x512 letterboxed frame, padding = the normalization mean colour (normalizes to ~0) */
    private fun fillPixels(img: Bitmap, w: Int, h: Int, input: InBuf): IntArray {
        val px = IntArray(w * h); img.getPixels(px, 0, w, 0, 0, w, h)
        val dst = input.px; java.util.Arrays.fill(dst, PAD_RGBA)
        for (y in 0 until h) { val row = y * w; val o0 = y * SIZE
            for (x in 0 until w) dst[o0 + x] = (px[row + x] shl 8) or 0xFF          // ARGB int -> RGBA (big-endian bytes R,G,B,A)
        }
        input.b.rewind(); input.b.asIntBuffer().put(dst); return px
    }

    private fun fillInput(img: Bitmap, w: Int, h: Int, input: FloatArray): IntArray {
        val px = IntArray(w * h); img.getPixels(px, 0, w, 0, 0, w, h)
        java.util.Arrays.fill(input, 0f)
        val plane = SIZE * SIZE
        for (y in 0 until h) { val row = y * w; val o0 = y * SIZE
            for (x in 0 until w) {
                val c = px[row + x]; val o = o0 + x
                input[o] = lutR[(c shr 16) and 255]; input[plane + o] = lutG[(c shr 8) and 255]; input[2 * plane + o] = lutB[c and 255]
            }
        }
        return px
    }

    override fun onDestroy() {
        super.onDestroy()
        encExec.execute { pipeline?.closeEncoder() }; decExec.execute { pipeline?.closeDecoder() }
        camExec.shutdown(); encExec.shutdown(); decExec.shutdown(); photoExec.shutdown(); trackExec.shutdown(); shiftExec.shutdown()
    }

    companion object { const val TAG = "SamLive"; const val SIZE = 512; const val MAX_TRACKS = 4; const val MAX_DEC_PER_FRAME = 2; const val MAX_DEC_PER_FRAME_NPU = MAX_TRACKS
        const val DEFAULT_MODEL = 8   // 85% int8 GPTQ, fused, on the NPU (best accuracy of the quantized models; COCO = fp16 within 0.2)
        const val PAD_RGBA = (124 shl 24) or (116 shl 16) or (104 shl 8) or 0xFF
        // object memory (see ObjectMemory)
        const val MEM_REFRESH = 5          // tracked frames between fingerprint refreshes
        const val MEM_BANK = 6             // fingerprints kept per object (the last 30 tracked frames)
        const val MEM_FP_MIN_SCORE = 0.7f  // only confident masks refresh the bank
        const val MEM_PROBATION = 0.9f     // a memory re-attach is re-checked 5 frames later; below this it was a look-alike (DAVIS: re-attaches are often wrong)
        const val MEM_NEG = 4              // look-alike fingerprints kept per object
        const val MEM_DRIFT = 0.5f         // tracked mask whose fingerprint scores below this against the bank = drifted: hold + search (DAVIS sim: memory-on leak 0.526 -> 0.499)
        const val MEM_VER_THR = 0.93f      // re-attach threshold on the mask-level verification score: ~2% false re-attachments on DAVIS
        const val MEM_TOKENS = 2           // decoder used for the search: 2-token graph (4 masks, best of 1..3); 3 = 3-token graph (single mask, lower mask IoU)
        const val MEM_EVERY = 2            // search on every 2nd frame: 1 tracked + 1 lost object 29.4 fps (every frame: 19.8 fps)
        const val MEM_PEAKS = 2            // clicks at the top similarity peaks (missing tokens are padding points)
        const val HELD_MAX = 150           // frames a lost object's region stays hidden (~5 s at 30 fps)
        const val SEARCH_MAX = 900         // frames the memory keeps searching (~30 s)
        const val HELD_GROW_EVERY = 3; const val HELD_GROW_MAX = 10   // the held region grows by one 2 px cell every 3 frames, 10 times at most
    }
}
