package com.tinyml.samlive

import android.content.ContentValues
import android.content.Context
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.FileDescriptor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * H.264 MP4 writer fed with ARGB frames (converted to YUV 4:2:0 here) and explicit timestamps, so every frame keeps the time its camera
 * frame was captured at: the video plays at the app's real frame rate, whatever that is (30 fps on the NPU, ~2 fps for the fp32 CPU model).
 * Not thread safe: used from the recorder thread only.
 */
class Mp4Writer(private val w: Int, private val h: Int, fd: FileDescriptor, bitrate: Int) {
    private val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    private val muxer = MediaMuxer(fd, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    private var track = -1
    private var lastPts = -1L
    private val info = MediaCodec.BufferInfo()
    private val row = ByteArray(w)
    var frames = 0
        private set

    init {
        val f = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, w, h).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate); setInteger(MediaFormat.KEY_FRAME_RATE, 30); setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        codec.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE); codec.start()
    }

    /** returns false if the frame was dropped (encoder input full or timestamp not increasing) */
    fun write(argb: IntArray, ptsUs: Long): Boolean {
        if (ptsUs <= lastPts) return false
        val idx = codec.dequeueInputBuffer(20_000)
        if (idx < 0) { drain(false); return false }
        val img = codec.getInputImage(idx)!!
        val yP = img.planes[0]; val uP = img.planes[1]; val vP = img.planes[2]
        val yb = yP.buffer; val ub = uP.buffer; val vb = vP.buffer
        val yRs = yP.rowStride; val yPs = yP.pixelStride; val uRs = uP.rowStride; val uPs = uP.pixelStride; val vRs = vP.rowStride; val vPs = vP.pixelStride
        for (y in 0 until h) {
            val o = y * w
            for (x in 0 until w) { val c = argb[o + x]; val r = (c shr 16) and 255; val g = (c shr 8) and 255; val b = c and 255
                row[x] = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).toByte() }
            if (yPs == 1) { yb.position(y * yRs); yb.put(row, 0, w) } else for (x in 0 until w) yb.put(y * yRs + x * yPs, row[x])
        }
        for (y in 0 until h / 2) {
            val o = 2 * y * w
            for (x in 0 until w / 2) {
                val c = argb[o + 2 * x]; val r = (c shr 16) and 255; val g = (c shr 8) and 255; val b = c and 255
                ub.put(y * uRs + x * uPs, (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).toByte())
                vb.put(y * vRs + x * vPs, (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).toByte())
            }
        }
        codec.queueInputBuffer(idx, 0, w * h * 3 / 2, ptsUs, 0)
        lastPts = ptsUs; frames++
        drain(false)
        return true
    }

    private fun drain(eos: Boolean) {
        while (true) {
            val o = codec.dequeueOutputBuffer(info, if (eos) 20_000 else 0)
            when {
                o == MediaCodec.INFO_TRY_AGAIN_LATER -> if (!eos) return
                o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> { track = muxer.addTrack(codec.outputFormat); muxer.start() }
                o >= 0 -> {
                    val buf = codec.getOutputBuffer(o)!!
                    if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) info.size = 0
                    if (info.size > 0 && track >= 0) { buf.position(info.offset); buf.limit(info.offset + info.size); muxer.writeSampleData(track, buf, info) }
                    codec.releaseOutputBuffer(o, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return
                }
            }
        }
    }

    fun finish() {
        try {
            val idx = codec.dequeueInputBuffer(100_000)
            if (idx >= 0) codec.queueInputBuffer(idx, 0, 0, lastPts + 1, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            drain(true)
        } finally {
            codec.stop(); codec.release()
            if (track >= 0) muxer.stop()
            muxer.release()
        }
    }
}

/**
 * One recording session (Rec button):
 *  - Movies/SAMLive/SAMLive_<t>.mp4 (shared storage): the effect-processed frames, i.e. what the screen shows, at the rate the app produces them;
 *  - <app files>/Movies/SAMLive_<t>_raw.mp4: every camera frame unprocessed (camera rate, ~30 fps), for offline leak evaluation;
 *  - <app files>/Movies/SAMLive_<t>_proc.csv + _masks.bin: per processed frame the camera timestamp, timings, track states and two bit-packed
 *    planes on the mw x mh mask grid (one cell = 2 px of the 512 frame): union of the tracked masks and union of the held "memory" regions,
 *    both thresholded at logit > -1 (where Redact's pixelation is at least half opaque); _raw.csv lists the raw frames' timestamps.
 * Both videos use the camera timestamps (relative to the first frame), so the streams are joined offline on [cam_ns].
 * Frames are converted and encoded on a single recorder thread; when it falls behind, frames are dropped and counted.
 */
class Recording(private val ctx: Context, val w: Int, val h: Int) {
    private val exec = Executors.newSingleThreadExecutor()
    private val pending = AtomicInteger(0)
    val name = "SAMLive_${System.currentTimeMillis()}"
    private val dir = File(ctx.getExternalFilesDir(Environment.DIRECTORY_MOVIES), "").apply { mkdirs() }
    private val procUri: Uri?
    private val procPfd: android.os.ParcelFileDescriptor?
    private var procFallback: FileOutputStream? = null
    private val rawOut = FileOutputStream(File(dir, "${name}_raw.mp4"))
    private var proc: Mp4Writer? = null
    private var raw: Mp4Writer? = null
    private val procCsv = File(dir, "${name}_proc.csv").bufferedWriter()
    private val rawCsv = File(dir, "${name}_raw.csv").bufferedWriter()
    private val maskOut = BufferedOutputStream(FileOutputStream(File(dir, "${name}_masks.bin")))
    private var maskOffset = 0L
    private var t0 = -1L
    @Volatile var dropRaw = 0; @Volatile var dropProc = 0
    private var nProc = 0; private var nRaw = 0
    val startMs = System.currentTimeMillis()

    init {
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "$name.mp4"); put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/SAMLive"); put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        procUri = ctx.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
        procPfd = procUri?.let { ctx.contentResolver.openFileDescriptor(it, "rw") }
        val fd = procPfd?.fileDescriptor ?: FileOutputStream(File(dir, "$name.mp4")).also { procFallback = it }.fd     // no shared storage: keep it in the app folder
        exec.execute { proc = Mp4Writer(w, h, fd, 6_000_000); raw = Mp4Writer(w, h, rawOut.fd, 6_000_000) }
        procCsv.write("idx,cam_ns,kind,model,mode,pre_ms,enc_ms,dec_ms,mem_ms,latency_ms,n_tracked,n_held,mw,mh,mask_offset,states\n")
        rawCsv.write("idx,cam_ns\n")
    }

    private fun pts(camNs: Long): Long { if (t0 < 0) t0 = camNs; return (camNs - t0) / 1000 }

    /** raw camera frame (ARGB, w x h), from the camera thread */
    fun addRaw(px: IntArray, camNs: Long) {
        if (stopped) return
        if (pending.get() > 10) { dropRaw++; return }
        pending.incrementAndGet()
        submit {
            try { if (raw?.write(px, pts(camNs)) == true) { rawCsv.write("$nRaw,$camNs\n"); nRaw++ } else dropRaw++ }
            catch (e: Throwable) { Log.e(TAG, "raw frame", e) } finally { pending.decrementAndGet() }
        }
    }

    /** processed frame + its metadata; [tracked]/[held]: bit-packed mw x mh planes (or null = empty) */
    fun addProc(px: IntArray, camNs: Long, meta: String, mw: Int, mh: Int, tracked: ByteArray?, held: ByteArray?, states: String) {
        if (stopped) return
        if (pending.get() > 14) { dropProc++; return }
        pending.incrementAndGet()
        submit {
            try {
                if (proc?.write(px, pts(camNs)) == true) {
                    val nb = (mw * mh + 7) / 8
                    maskOut.write(tracked ?: ByteArray(nb)); maskOut.write(held ?: ByteArray(nb))
                    procCsv.write("$nProc,$camNs,$meta,$mw,$mh,$maskOffset,$states\n"); maskOffset += 2L * nb; nProc++
                } else dropProc++
            } catch (e: Throwable) { Log.e(TAG, "proc frame", e) } finally { pending.decrementAndGet() }
        }
    }

    /** finish both files on the recorder thread; [done] gets a one-line summary */
    @Volatile private var stopped = false
    /** frames that race with stop() (camera / decoder threads) are simply not recorded */
    private fun submit(r: () -> Unit) { try { exec.execute(r) } catch (e: java.util.concurrent.RejectedExecutionException) { pending.decrementAndGet() } }

    fun stop(done: (String) -> Unit) {
        stopped = true
        exec.execute {
            var msg: String
            try {
                proc?.finish(); raw?.finish(); procCsv.close(); rawCsv.close(); maskOut.close(); rawOut.close(); procPfd?.close(); procFallback?.close()
                procUri?.let { u -> ctx.contentResolver.update(u, ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }, null, null) }
                val secs = (System.currentTimeMillis() - startMs) / 1000f
                msg = "Saved Movies/SAMLive/$name.mp4: $nProc frames (%.1f fps), raw $nRaw frames; dropped %d/%d".format(nProc / secs, dropProc, dropRaw)
                File(dir, "${name}_summary.txt").writeText("$msg\nduration_s=$secs w=$w h=$h\n")
            } catch (e: Throwable) { Log.e(TAG, "stop", e); msg = "recording failed: ${e.message}" }
            Log.i(TAG, "REC $msg")
            done(msg)
        }
        exec.shutdown()
    }

    companion object {
        const val TAG = "SamLive"
        /** bit-pack (logit > thr) of the mw x mh part of 256-grid logit masks (row-major, LSB first); null if no mask */
        fun packUnion(masks: List<FloatArray>, mw: Int, mh: Int, thr: Float = -1f): ByteArray? {
            if (masks.isEmpty()) return null
            val out = ByteArray((mw * mh + 7) / 8)
            for (y in 0 until mh) for (x in 0 until mw) {
                var on = false
                for (m in masks) if (m[y * 256 + x] > thr) { on = true; break }
                if (on) { val i = y * mw + x; out[i shr 3] = (out[i shr 3].toInt() or (1 shl (i and 7))).toByte() }
            }
            return out
        }
    }
}
