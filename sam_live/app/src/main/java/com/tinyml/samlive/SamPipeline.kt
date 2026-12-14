package com.tinyml.samlive

import android.content.Context
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.roundToInt

/**
 * EfficientViT-SAM-L0 on the phone, split the way the benchmarks showed to be fastest:
 *   1. encoder (fp16 weights, 512x512)  -> LiteRT GPU        (about 34 ms)
 *   2. LayerNorm2d of the neck output   -> CPU                (the GPU delegate computes it wrongly)
 *   3. sparse prompt embedding (click)  -> CPU, a few floats
 *   4. mask decoder                     -> LiteRT CPU/XNNPACK (the GPU delegate rejects its 3-D tensors)
 * The encoder half ([loadEncoder], [encode], [selfTest]) and the decoder half ([loadDecoder], [decode], [tuneDecoder]) each have to be
 * used from a single thread (their own), so the two can run in parallel on consecutive frames.
 */
class SamPipeline(private val context: Context) {

    class Result(val masks: FloatArray, val scores: FloatArray, val decMs: Float)

    // constants exported by scripts/export_app_constants.py: positional-encoding matrix [2,128], point embeddings, LayerNorm2d affine
    private val gauss = FloatArray(2 * 128)
    private val posPoint = FloatArray(256)
    private val padPoint = FloatArray(256)
    private val lnWeight = FloatArray(256)
    private val lnBias = FloatArray(256)
    private val cornerTL = FloatArray(256)      // point embedding 2: box top-left corner
    private val cornerBR = FloatArray(256)      // point embedding 3: box bottom-right corner

    // encoder half
    private var encEnv: Environment? = null
    private var encoder: CompiledModel? = null
    private var encIn: List<TensorBuffer> = emptyList()
    private var encOut: List<TensorBuffer> = emptyList()

    // decoder half
    private var decEnv: Environment? = null
    private var decoder: CompiledModel? = null
    private var decIn: List<TensorBuffer> = emptyList()
    private var decOut: List<TensorBuffer> = emptyList()
    private val sparse = FloatArray(2 * 256)
    // tracking decoder: three prompt tokens (positive point on the object + the two box corners), see scripts/track_multi_test.py
    /** one box+point decoder instance with its own buffers: several run in parallel, one object each */
    inner class TrackDec(val model: CompiledModel) {
        val tdIn: List<TensorBuffer> = model.createInputBuffers(); val tdOut: List<TensorBuffer> = model.createOutputBuffers()
        val sparse3 = FloatArray(3 * 256); var gen = -1L
    }
    private val trackDecs = ArrayList<TrackDec>()
    val trackWorkers: Int get() = trackDecs.size
    var xnnFlags: Int? = null                          // XNNPACK delegate flags for the decoders (e.g. force fp16)
    var decoderThreads = 0
        private set

    private val baseLnW = FloatArray(256); private val baseLnB = FloatArray(256)
    init {
        val c = ByteBuffer.wrap(context.assets.open("constants.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        c.get(gauss); c.get(posPoint); c.get(padPoint); c.get(lnWeight); c.get(lnBias); c.get(cornerTL); c.get(cornerBR)
        lnWeight.copyInto(baseLnW); lnBias.copyInto(baseLnB)
    }

    /** the final LayerNorm2d runs on the CPU; a retrained (pruned) encoder has its own LN affine, shipped as <asset>.ln.f32 (256 weights + 256 biases).
     *  Without that file the original model's LN is used (1.2-1.4% embedding error for the distilled 85% models). */
    private fun loadLn(asset: String) {
        try {
            val b = ByteBuffer.wrap(context.assets.open("$asset.ln.f32").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            b.get(lnWeight); b.get(lnBias); Log.i(TAG, "own LayerNorm for $asset")
        } catch (e: java.io.IOException) { baseLnW.copyInto(lnWeight); baseLnB.copyInto(lnBias) }
    }

    // ------------------------------------------------------------------ encoder half
    /** returns the accelerator the encoder ended up on */
    fun loadEncoder(asset: String = ENCODER): String {
        encoder?.close(); encoder = null; npuSession?.close(); npuSession = null; cpuSession?.close(); cpuSession = null; fusedInput = false; npuMode = false
        loadLn(asset)
        if (asset.endsWith(CPU_SUFFIX)) return loadCpuEncoder(asset)
        if (asset.endsWith(".onnx")) return loadNpuEncoder(asset)
        val env = encEnv ?: Environment.create(context).also { encEnv = it }
        val gpu = CompiledModel.Options(Accelerator.GPU).apply {
            gpuOptions = CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP16)
        }
        var backend = "GPU"
        val model = try {
            CompiledModel.create(context.assets, asset, gpu, env)
        } catch (e: Exception) {
            Log.e(TAG, "GPU encoder failed, falling back to CPU", e); backend = "CPU (GPU failed)"
            CompiledModel.create(context.assets, asset, CompiledModel.Options(Accelerator.CPU), env)
        }
        encoder = model; encIn = model.createInputBuffers(); encOut = model.createOutputBuffers()
        Log.i(TAG, "encoder $asset loaded on $backend")
        return backend
    }

    // ---- Hexagon NPU encoder: ONNX Runtime + QNN EP, fp16 math, the graph ends before LayerNorm2d like the LiteRT one
    private var ortEnv: ai.onnxruntime.OrtEnvironment? = null
    private var npuSession: ai.onnxruntime.OrtSession? = null
    private val npuIn: java.nio.FloatBuffer = java.nio.ByteBuffer.allocateDirect(3 * 512 * 512 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val npuRaw = FloatArray(256 * 64 * 64)

    /** ORT session on the Hexagon NPU (QNN HTP, fp16, burst). The asset is copied to filesDir; the compiled HTP graph is cached next to it
     *  (the first load compiles, later loads reuse it). */
    private fun npuSessionFor(asset: String): ai.onnxruntime.OrtSession {
        // cache key = asset name + APK install time: a reinstalled APK may carry a different model of the same size, so it is recompiled once
        val dir = context.filesDir; val stamp = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val base = asset.removeSuffix(".onnx"); val key = base + "_" + stamp; val model = java.io.File(dir, "$key.onnx")
        dir.listFiles()?.filter { it.name.startsWith(base) && !it.name.startsWith(key) }?.forEach { it.delete() }   // stale copies / compiled graphs
        if (!model.exists()) context.assets.open(asset).use { i -> model.outputStream().use { o -> i.copyTo(o) } }
        val ctx = java.io.File(dir, key + "_ctx.onnx")
        android.system.Os.setenv("ADSP_LIBRARY_PATH", context.applicationInfo.nativeLibraryDir, true)
        val env = ortEnv ?: ai.onnxruntime.OrtEnvironment.getEnvironment().also { ortEnv = it }
        val so = ai.onnxruntime.OrtSession.SessionOptions()
        so.addQnn(mapOf("backend_path" to "libQnnHtp.so", "enable_htp_fp16_precision" to "1", "htp_performance_mode" to "burst"))
        val t0 = System.nanoTime(); val cached = ctx.exists()
        val s = if (cached) env.createSession(ctx.absolutePath, so) else {
            so.addConfigEntry("ep.context_enable", "1"); so.addConfigEntry("ep.context_file_path", ctx.absolutePath)
            env.createSession(model.absolutePath, so)
        }
        Log.i(TAG, "NPU session $asset ready in ${(System.nanoTime() - t0) / 1e9} s (context cache ${if (cached) "present" else "missing, compiled"})")
        return s
    }

    // ---- true fp32 baseline: the original exported encoder (outputs/onnx/efficientvit_sam_l0_encoder_sim.onnx, fp32, LayerNorm2d inside the
    // graph) on ONNX Runtime's CPU execution provider, no QNN. Same input as the GPU models (normalised CHW floats, zero padded).
    private var cpuSession: ai.onnxruntime.OrtSession? = null
    var cpuThreads = 6                 // fastest in the app: 6 threads 843 ms, 8 threads 979 ms, 4 threads 1041 ms

    private fun loadCpuEncoder(asset: String): String {
        val f = java.io.File(context.filesDir, asset)
        if (!f.exists() || f.length() != context.assets.openFd(asset).use { it.length }) context.assets.open(asset).use { i -> f.outputStream().use { o -> i.copyTo(o) } }
        val env = ortEnv ?: ai.onnxruntime.OrtEnvironment.getEnvironment().also { ortEnv = it }
        val so = ai.onnxruntime.OrtSession.SessionOptions()
        so.setIntraOpNumThreads(cpuThreads); so.setOptimizationLevel(ai.onnxruntime.OrtSession.SessionOptions.OptLevel.ALL_OPT)
        val t0 = System.nanoTime(); cpuSession = env.createSession(f.absolutePath, so)
        Log.i(TAG, "CPU fp32 session $asset ready in ${(System.nanoTime() - t0) / 1e9} s, $cpuThreads threads")
        val err = selfTest(FloatArray(256 * 64 * 64)); Log.i(TAG, "CPU fp32 selftest error vs original PyTorch embedding: $err")
        return "CPU fp32 ($cpuThreads thr)"
    }

    private fun loadNpuEncoder(asset: String): String {
        npuSession = npuSessionFor(asset)
        npuMode = true
        fusedInput = npuSession!!.inputNames.contains("pixels")
        val err = selfTest(FloatArray(256 * 64 * 64)); Log.i(TAG, "NPU selftest error vs original PyTorch embedding: $err")
        return "NPU"
    }
    private var npuMode = false
    /** fused encoder (scripts/fuse_io.py): takes uint8 RGBA pixels [1,512,512,4] (letterbox padded with the mean colour) and returns the
     *  LayerNorm-ed embedding; normalization and LayerNorm2d run inside the NPU graph instead of on the CPU */
    @Volatile var fusedInput = false
        private set

    /** fused path: RGBA bytes -> embedding [256,64,64] in [out]; returns ms */
    fun encodePixels(pixels: java.nio.ByteBuffer, out: FloatArray): Float {
        val s = npuSession!!; val t0 = System.nanoTime()
        pixels.rewind()
        val t = ai.onnxruntime.OnnxTensor.createTensor(ortEnv, pixels, longArrayOf(1, 512, 512, 4), ai.onnxruntime.OnnxJavaType.UINT8)
        val res = s.run(mapOf("pixels" to t)); val t1 = System.nanoTime()
        val fb = (res[0] as ai.onnxruntime.OnnxTensor).floatBuffer; fb.rewind(); fb.get(out); res.close(); t.close(); val t2 = System.nanoTime()
        if (++encCalls % 30 == 0) android.util.Log.i("SamLive", "ENC(NPU fused) run=%.1f read=%.1f ms".format((t1 - t0) / 1e6f, (t2 - t1) / 1e6f))
        return (t2 - t0) / 1e6f
    }
    private val selfPix: java.nio.ByteBuffer by lazy { java.nio.ByteBuffer.allocateDirect(4 * 512 * 512) }

    /** input: normalized CHW float image [3,512,512] -> LayerNorm2d-ed embedding [256,64,64] written to [out]; returns ms */
    fun encode(input: FloatArray, out: FloatArray): Float {
        cpuSession?.let { cs ->        // fp32 CPU: the graph already ends with LayerNorm2d
            val t0 = System.nanoTime()
            npuIn.rewind(); npuIn.put(input); npuIn.rewind()
            val t = ai.onnxruntime.OnnxTensor.createTensor(ortEnv, npuIn, longArrayOf(1, 3, 512, 512))
            val res = cs.run(mapOf(cs.inputNames.first() to t))
            val fb = (res[0] as ai.onnxruntime.OnnxTensor).floatBuffer; fb.rewind(); fb.get(out); res.close(); t.close()
            return (System.nanoTime() - t0) / 1e6f
        }
        val s = npuSession
        if (s != null) {
            val t0 = System.nanoTime()
            npuIn.rewind(); npuIn.put(input); npuIn.rewind()
            val t = ai.onnxruntime.OnnxTensor.createTensor(ortEnv, npuIn, longArrayOf(1, 3, 512, 512))
            val res = s.run(mapOf(s.inputNames.first() to t)); val t1 = System.nanoTime()
            val fb = (res[0] as ai.onnxruntime.OnnxTensor).floatBuffer; fb.rewind(); fb.get(npuRaw); res.close(); t.close(); val t2 = System.nanoTime()
            layerNorm2d(npuRaw, out); val t3 = System.nanoTime()
            if (++encCalls % 30 == 0) android.util.Log.i("SamLive", "ENC(NPU) run=%.1f read=%.1f ln=%.1f ms".format((t1 - t0) / 1e6f, (t2 - t1) / 1e6f, (t3 - t2) / 1e6f))
            return (t3 - t0) / 1e6f
        }
        val t0 = System.nanoTime()
        encIn[0].writeFloat(input); val t1 = System.nanoTime()
        encoder!!.run(encIn, encOut); val t2 = System.nanoTime()
        val raw = encOut[0].readFloat(); val t3 = System.nanoTime()
        layerNorm2d(raw, out); val t4 = System.nanoTime()
        if (++encCalls % 30 == 0) android.util.Log.i("SamLive", "ENC write=%.1f run=%.1f read=%.1f ln=%.1f ms".format((t1 - t0) / 1e6f, (t2 - t1) / 1e6f, (t3 - t2) / 1e6f, (t4 - t3) / 1e6f))
        return (t4 - t0) / 1e6f
    }

    private var encCalls = 0
    private val lnExec = java.util.concurrent.Executors.newFixedThreadPool(3)
    private val lnMean = FloatArray(64 * 64); private val lnInv = FloatArray(64 * 64)

    /** LayerNorm2d over the 256 channels at each of the 64x64 positions (eps 1e-6). Channel-major loops (sequential memory), split into 4 position ranges
     *  that run on 4 threads (the encoder thread plus 3 helpers): it took 6-9 ms single-threaded in the live app */
    private fun layerNorm2d(x: FloatArray, out: FloatArray) {
        val hw = 64 * 64; val parts = 1; val step = hw / parts
        fun range(p0: Int, p1: Int) {
            for (p in p0 until p1) lnMean[p] = 0f
            for (ch in 0 until 256) { val o = ch * hw; for (p in p0 until p1) lnMean[p] += x[o + p] }
            for (p in p0 until p1) lnMean[p] /= 256f
            for (p in p0 until p1) lnInv[p] = 0f
            for (ch in 0 until 256) { val o = ch * hw; for (p in p0 until p1) { val d = x[o + p] - lnMean[p]; lnInv[p] += d * d } }
            for (p in p0 until p1) lnInv[p] = 1f / sqrt(lnInv[p] / 256f + 1e-6f)
            for (ch in 0 until 256) {
                val o = ch * hw; val wgt = lnWeight[ch]; val bias = lnBias[ch]
                for (p in p0 until p1) out[o + p] = (x[o + p] - lnMean[p]) * lnInv[p] * wgt + bias
            }
        }
        val fs = (1 until parts).map { i -> lnExec.submit { range(i * step, (i + 1) * step) } }
        range(0, step); fs.forEach { it.get() }
    }

    /** development check against the PyTorch embedding in the assets; leaves the embedding in [out]; returns the relative L2 error */
    fun selfTest(out: FloatArray): Float {
        fun read(name: String): FloatArray {
            val b = ByteBuffer.wrap(context.assets.open(name).readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            return FloatArray(b.remaining()).also { b.get(it) }
        }
        val x = read("selftest_input.f32")
        if (fusedInput) {   // the float test input back to RGBA pixels (exact inverse of the normalization, zero padding -> mean colour)
            val m = floatArrayOf(123.675f, 116.28f, 103.53f); val sd = floatArrayOf(58.395f, 57.12f, 57.375f); val pl = 512 * 512
            selfPix.rewind()
            for (i in 0 until pl) { for (c in 0 until 3) selfPix.put((x[c * pl + i] * sd[c] + m[c]).roundToInt().coerceIn(0, 255).toByte()); selfPix.put(255.toByte()) }
            encodePixels(selfPix, out)
        } else encode(x, out)
        val ref = read("selftest_ref.f32")
        var num = 0.0; var den = 0.0
        for (i in ref.indices) { val d = (out[i] - ref[i]).toDouble(); num += d * d; den += ref[i].toDouble() * ref[i] }
        return sqrt(num / den).toFloat()
    }

    // ------------------------------------------------------------------ decoder half
    // ---- Hexagon NPU decoders (ORT QNN, fp16): 2-token (click / box) and 3-token (tracking box + point) graphs, exported without the
    // repeat_interleave (Tile) op that crashed the QNN HTP compiler (scripts/export_decoder_npu.py). 5.1-5.2 ms vs ~25 ms on 4 CPU threads;
    // COCO masks identical to fp32 (1119 prompts, scripts/eval_dec_npu.py). When loaded, decode/decodeBox/decodeBoxPoint use them.
    private var npuDec2: ai.onnxruntime.OrtSession? = null
    private var npuDec3: ai.onnxruntime.OrtSession? = null
    private val npuEmb: java.nio.FloatBuffer = java.nio.ByteBuffer.allocateDirect(256 * 64 * 64 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val npuSp2: java.nio.FloatBuffer = java.nio.ByteBuffer.allocateDirect(2 * 256 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val npuSp3: java.nio.FloatBuffer = java.nio.ByteBuffer.allocateDirect(3 * 256 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private var npuEmbGen = -1L
    val npuDecoder: Boolean get() = npuDec2 != null

    fun loadNpuDecoders() {
        npuDec2?.close(); npuDec3?.close()
        npuDec2 = npuSessionFor(DECODER_NPU2); npuDec3 = npuSessionFor(DECODER_NPU3)
    }

    @Synchronized private fun runNpuDec(s: ai.onnxruntime.OrtSession, embedding: FloatArray, sp: FloatArray, spBuf: java.nio.FloatBuffer, t: Int, t0: Long): Result {
        if (npuEmbGen != embGen || embStamp !== embedding) { npuEmb.rewind(); npuEmb.put(embedding); npuEmb.rewind(); npuEmbGen = embGen }
        spBuf.rewind(); spBuf.put(sp, 0, t * 256); spBuf.rewind()
        val e = ai.onnxruntime.OnnxTensor.createTensor(ortEnv, npuEmb, longArrayOf(1, 256, 64, 64))
        val q = ai.onnxruntime.OnnxTensor.createTensor(ortEnv, spBuf, longArrayOf(1, t.toLong(), 256))
        val res = s.run(mapOf("image_embeddings" to e, "sparse" to q))
        val mb = (res[0] as ai.onnxruntime.OnnxTensor).floatBuffer; val masks = FloatArray(mb.remaining()); mb.get(masks)
        val sb = (res[1] as ai.onnxruntime.OnnxTensor).floatBuffer; val scores = FloatArray(sb.remaining()); sb.get(scores)
        res.close(); e.close(); q.close()
        return Result(masks, scores, (System.nanoTime() - t0) / 1e6f)
    }

    fun loadDecoder(threads: Int) {
        decoder?.close()
        if (decEnv == null) decEnv = Environment.create(context)
        val cpu = CompiledModel.Options(Accelerator.CPU).apply { cpuOptions = CompiledModel.CpuOptions(threads, xnnFlags, null) }
        val model = CompiledModel.create(context.assets, DECODER, cpu, decEnv!!)
        decoder = model; decIn = model.createInputBuffers(); decOut = model.createOutputBuffers(); decoderThreads = threads
    }

    /** the 3-token decoder used for tracking (box + a positive point on the object); same thread count as the click decoder */
    fun loadTrackDecoder(threads: Int) {
        trackDecs.forEach { it.model.close() }; trackDecs.clear()
        val per = threads                                           // one worker: two parallel workers made 3 objects slower (84 -> 120 ms) on this phone
        for (i in 0 until 1) {
            val cpu = CompiledModel.Options(Accelerator.CPU).apply { cpuOptions = CompiledModel.CpuOptions(per, xnnFlags, null) }
            trackDecs.add(TrackDec(CompiledModel.create(context.assets, TRACK_DECODER, cpu, decEnv!!)))
        }
    }

    /** the phone has fast and slow cores, so more threads is not always faster: measure and keep the best count */
    fun tuneDecoder(embedding: FloatArray, candidates: List<Int> = listOf(2, 3, 4, 6, 8)): Int {
        var refMask: FloatArray? = null
        if (xnnFlags != null) { val f = xnnFlags; xnnFlags = null; loadDecoder(4); setEmbedding(embedding); refMask = decode(embedding, 256f, 256f).masks; xnnFlags = f }
        var best = candidates.first(); var bestMs = Float.MAX_VALUE; val meds = HashMap<Int, Float>()
        for (t in candidates) {
            loadDecoder(t); setEmbedding(embedding)
            val times = FloatArray(8) { decode(embedding, 256f, 256f).decMs }.sorted()
            val med = times[times.size / 2]; meds[t] = med
            Log.i(TAG, "DECTUNE threads=$t median decode ${"%.1f".format(med)} ms (min ${"%.1f".format(times[0])})")
            if (med < bestMs) { bestMs = med; best = t }
        }
        best = candidates.first { (meds[it] ?: Float.MAX_VALUE) <= 1.05f * bestMs }     // fewest threads that are nearly as fast
        loadDecoder(best); loadTrackDecoder(best)
        if (refMask != null) {
            setEmbedding(embedding); val m = decode(embedding, 256f, 256f).masks
            for (k in 0..3) { var i = 0; var u = 0; for (j in 0 until 256 * 256) { val a = refMask[k * 65536 + j] > 0f; val b = m[k * 65536 + j] > 0f; if (a && b) i++; if (a || b) u++ }
                Log.i(TAG, "XNNCHECK flags=$xnnFlags mask$k IoU vs fp32 = ${if (u > 0) i.toFloat() / u else 1f}") }
        }
        Log.i(TAG, "DECTUNE chosen threads=$best")
        return best
    }

    /** click at (x, y) in the 1024-long-side frame of the SAM decoder (= 2x the 512 px encoder input frame) */
    private fun sparsePrompt(x: Float, y: Float) {
        val cx = ((x + 0.5f) / 1024f) * 2f - 1f
        val cy = ((y + 0.5f) / 1024f) * 2f - 1f
        for (k in 0 until 128) {
            val a = 2.0 * PI * (cx * gauss[k] + cy * gauss[128 + k])
            sparse[k] = sin(a).toFloat() + posPoint[k]
            sparse[128 + k] = cos(a).toFloat() + posPoint[128 + k]
        }
        for (k in 0 until 256) sparse[256 + k] = padPoint[k]      // padding point (label -1)
    }

    /** box prompt (corners in the 512 px encoder frame): the two prompt slots hold the two corners instead of point + padding */
    private fun sparseBox(x0: Float, y0: Float, x1: Float, y1: Float) {
        fun put(x: Float, y: Float, off: Int, corner: FloatArray) {
            val cx = ((x * 2f + 0.5f) / 1024f) * 2f - 1f
            val cy = ((y * 2f + 0.5f) / 1024f) * 2f - 1f
            for (k in 0 until 128) {
                val a = 2.0 * PI * (cx * gauss[k] + cy * gauss[128 + k])
                sparse[off + k] = sin(a).toFloat() + corner[k]
                sparse[off + 128 + k] = cos(a).toFloat() + corner[128 + k]
            }
        }
        put(x0, y0, 0, cornerTL); put(x1, y1, 256, cornerBR)
    }

    /** decode a box (512 px encoder frame coordinates); the single-mask output (index 0) is the one SAM uses for boxes */
    fun decodeBox(embedding: FloatArray, x0: Float, y0: Float, x1: Float, y1: Float): Result {
        val t0 = System.nanoTime()
        sparseBox(x0, y0, x1, y1)
        npuDec2?.let { return runNpuDec(it, embedding, sparse, npuSp2, 2, t0) }
        decIn[0].writeFloat(embedding)
        decIn[1].writeFloat(sparse)
        decoder!!.run(decIn, decOut)
        return Result(decOut[0].readFloat(), decOut[1].readFloat(), (System.nanoTime() - t0) / 1e6f)
    }

    private fun putPoint(x: Float, y: Float, off: Int, extra: FloatArray, dst: FloatArray) {
        val cx = ((x * 2f + 0.5f) / 1024f) * 2f - 1f
        val cy = ((y * 2f + 0.5f) / 1024f) * 2f - 1f
        for (k in 0 until 128) {
            val a = 2.0 * PI * (cx * gauss[k] + cy * gauss[128 + k])
            dst[off + k] = sin(a).toFloat() + extra[k]
            dst[off + 128 + k] = cos(a).toFloat() + extra[128 + k]
        }
    }

    private var embStamp: FloatArray? = null; private var embGen = 0L
    private var clickGen = -1L; private var trackGen = -1L

    /** call once per frame with the new embedding; the 4 MB copy into each decoder's input buffer then happens at most once per frame, not once per object */
    fun setEmbedding(embedding: FloatArray) { embStamp = embedding; embGen++ }

    /** tracking prompt (512 px frame coordinates): box corners + a positive point on the object. Using the point as well as the box cut the
     *  number of tracks that lose their object over 40 feedback iterations from 12/48 to 4/48 in scripts/track_multi_test.py. Output index 0. */
    fun decodeBoxPoint(embedding: FloatArray, x0: Float, y0: Float, x1: Float, y1: Float, px: Float, py: Float, worker: Int = 0): Result {
        val t0 = System.nanoTime(); val d = trackDecs[worker]
        putPoint(px, py, 0, posPoint, d.sparse3); putPoint(x0, y0, 256, cornerTL, d.sparse3); putPoint(x1, y1, 512, cornerBR, d.sparse3)
        npuDec3?.let { return runNpuDec(it, embedding, d.sparse3, npuSp3, 3, t0) }
        if (d.gen != embGen) { d.tdIn[0].writeFloat(embedding); d.gen = embGen }
        d.tdIn[1].writeFloat(d.sparse3)
        d.model.run(d.tdIn, d.tdOut)
        return Result(d.tdOut[0].readFloat(), d.tdOut[1].readFloat(), (System.nanoTime() - t0) / 1e6f)
    }

    /** object-memory prompt: up to [n] positive clicks (512 px frame, pts = x0,y0,x1,y1,...). With 3 tokens (3-token graph, single-mask
     *  output only on the NPU) the clicks fill all slots; with 2 tokens (2-token graph, 4 outputs) 1 click + padding or 2 clicks. Missing
     *  clicks become padding points. Returns the decoder's raw outputs (masks [k,256,256], scores [k]). */
    fun decodePoints(embedding: FloatArray, pts: FloatArray, tokens: Int, worker: Int = 0): Result {
        val t0 = System.nanoTime(); val n = pts.size / 2
        if (tokens == 2) {
            for (k in 0 until 2) if (k < n) putPoint(pts[2 * k], pts[2 * k + 1], 256 * k, posPoint, sparse) else for (q in 0 until 256) sparse[256 * k + q] = padPoint[q]
            npuDec2?.let { return runNpuDec(it, embedding, sparse, npuSp2, 2, t0) }
            if (clickGen != embGen) { decIn[0].writeFloat(embedding); clickGen = embGen }
            decIn[1].writeFloat(sparse); decoder!!.run(decIn, decOut)
            return Result(decOut[0].readFloat(), decOut[1].readFloat(), (System.nanoTime() - t0) / 1e6f)
        }
        val d = trackDecs[worker]
        for (k in 0 until 3) if (k < n) putPoint(pts[2 * k], pts[2 * k + 1], 256 * k, posPoint, d.sparse3) else for (q in 0 until 256) d.sparse3[256 * k + q] = padPoint[q]
        npuDec3?.let { return runNpuDec(it, embedding, d.sparse3, npuSp3, 3, t0) }
        if (d.gen != embGen) { d.tdIn[0].writeFloat(embedding); d.gen = embGen }
        d.tdIn[1].writeFloat(d.sparse3); d.model.run(d.tdIn, d.tdOut)
        return Result(d.tdOut[0].readFloat(), d.tdOut[1].readFloat(), (System.nanoTime() - t0) / 1e6f)
    }

    /** decode a positive click given in the 512 px encoder frame */
    fun decode(embedding: FloatArray, x512: Float, y512: Float): Result {
        val t0 = System.nanoTime()
        sparsePrompt(x512 * 2f, y512 * 2f)
        npuDec2?.let { return runNpuDec(it, embedding, sparse, npuSp2, 2, t0) }
        if (clickGen != embGen) { decIn[0].writeFloat(embedding); clickGen = embGen }
        decIn[1].writeFloat(sparse)
        decoder!!.run(decIn, decOut)
        val masks = decOut[0].readFloat()      // [1,4,256,256] logits
        val scores = decOut[1].readFloat()     // [1,4] predicted IoU
        return Result(masks, scores, (System.nanoTime() - t0) / 1e6f)
    }

    fun closeEncoder() { encoder?.close(); encEnv?.close(); cpuSession?.close() }
    fun closeDecoder() { npuDec2?.close(); npuDec3?.close(); decoder?.close(); trackDecs.forEach { it.model.close() }; decEnv?.close() }

    companion object {
        const val TAG = "SamPipeline"
        const val ENCODER = "l0_encoder_litert_gpu_fp16weights.tflite"
        const val DECODER = "sam_decoder_prompt_embeddings_in.tflite"
        const val TRACK_DECODER = "sam_decoder_box_point.tflite"
        const val DECODER_NPU2 = "sam_decoder_npu2.onnx"
        const val DECODER_NPU3 = "sam_decoder_npu3.onnx"
        const val CPU_SUFFIX = "_cpu.onnx"          // encoder assets run on the ORT CPU provider in fp32
    }
}
