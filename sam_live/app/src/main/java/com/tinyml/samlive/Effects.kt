package com.tinyml.samlive

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.min

/**
 * Image effects applied through the SAM masks (one mask per selected object), on the same camera frame the masks were computed from.
 * Works at any frame resolution: the 256-grid logits are bilinearly upsampled to the frame, and the block / blur sizes are relative to the width.
 * RECOLOR   hue of each masked object changes (brightness and texture kept)
 * REDACT    masked objects are pixelated; the mask edge is made generous on purpose (a missed strip would leak the object)
 * SPOTLIGHT everything outside the masks is blurred, desaturated and dimmed
 * OUTLINE   masks tinted in one colour per object (the live overlay uses its own cheaper bitmap, this is for saved photos)
 * Held regions (object memory: a lost object's last-seen region, [held] flags) are drawn "lighter" so they read as "last seen here":
 * in REDACT a finer pixelation (still full strength: it keeps hiding a partly occluded object), in RECOLOR / OUTLINE a weaker effect,
 * and in every mode a thin dashed white outline. Tracked objects are drawn as before and win where the two overlap.
 */
object Effects {
    const val RECOLOR = 1
    const val REDACT = 2
    const val SPOTLIGHT = 3
    const val OUTLINE = 4

    val PALETTE = intArrayOf(0x1E90FF, 0x32CD32, 0xFF8C00, 0xDA70D6)

    /** [masks]: one FloatArray(256*256) of decoder logits per object; [mw]x[mh] = the part of the 256 grid that covers the frame; [hues] per object (recolor) */
    fun render(frame: Bitmap, masks: List<FloatArray>, hues: FloatArray, mw: Int, mh: Int, mode: Int, held: BooleanArray? = null): Bitmap {
        val w = frame.width; val h = frame.height
        val px = IntArray(w * h); frame.getPixels(px, 0, w, 0, 0, w, h)
        val lo = if (mode == REDACT) -2.5f else -1.5f

        // per-pixel coverage = max over the objects of the bilinearly upsampled logits; owner = the object that gives it
        val alpha = FloatArray(w * h); val owner = ByteArray(w * h)
        val anyHeld = held != null && held.any { it }
        val alphaH = if (anyHeld) FloatArray(w * h) else alpha; val ownerH = if (anyHeld) ByteArray(w * h) else owner
        val x0s = IntArray(w); val x1s = IntArray(w); val wxs = FloatArray(w)
        for (x in 0 until w) { val fx = ((x + 0.5f) * mw / w - 0.5f).coerceIn(0f, mw - 1f); x0s[x] = fx.toInt(); x1s[x] = min(x0s[x] + 1, mw - 1); wxs[x] = fx - x0s[x] }
        for (y in 0 until h) {
            val fy = ((y + 0.5f) * mh / h - 0.5f).coerceIn(0f, mh - 1f); val y0 = fy.toInt(); val y1 = min(y0 + 1, mh - 1); val wy = fy - y0
            for (k in masks.indices) {
                val m = masks[k]
                for (x in 0 until w) {
                    val x0 = x0s[x]; val x1 = x1s[x]; val wx = wxs[x]
                    val l = (m[y0 * 256 + x0] * (1 - wx) + m[y0 * 256 + x1] * wx) * (1 - wy) + (m[y1 * 256 + x0] * (1 - wx) + m[y1 * 256 + x1] * wx) * wy
                    val a = ((l - lo) / 3f).coerceIn(0f, 1f)
                    if (anyHeld && held!![k]) { if (a > alphaH[y * w + x]) { alphaH[y * w + x] = a; ownerH[y * w + x] = k.toByte() } }
                    else if (a > alpha[y * w + x]) { alpha[y * w + x] = a; owner[y * w + x] = k.toByte() }
                }
            }
        }

        if (anyHeld) drawHeld(frame, px, alphaH, ownerH, hues, w, h, mode)
        when (mode) {
            RECOLOR -> {
                val hsv = FloatArray(3)
                for (i in px.indices) {
                    val a = alpha[i]; if (a <= 0f) continue
                    Color.colorToHSV(px[i], hsv); hsv[0] = hues[owner[i].toInt()]; hsv[1] = maxOf(hsv[1], 0.55f)
                    px[i] = mix(px[i], Color.HSVToColor(hsv), a)
                }
            }
            REDACT -> {
                val block = maxOf(w / 20, 8)                   // pixel block = 1/20 of the frame width, whatever the resolution
                val big = scaled(frame, w / block, h / block, false, w, h)
                for (i in px.indices) { val a = alpha[i]; if (a > 0f) px[i] = mix(px[i], big[i], a) }
            }
            SPOTLIGHT -> {
                val blur = scaled(frame, w / 8, h / 8, true, w, h)
                for (i in px.indices) {
                    val a = alpha[i]; if (a >= 1f) continue
                    val c = blur[i]; val g = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)) * 0.5f
                    val gi = g.toInt().coerceIn(0, 255)
                    px[i] = mix(px[i], Color.rgb(gi, gi, gi), 1f - a)
                }
            }
            OUTLINE -> for (i in px.indices) { val a = alpha[i]; if (a > 0f) px[i] = mix(px[i], 0xFF000000.toInt() or PALETTE[owner[i].toInt() % PALETTE.size], 0.45f * a) }
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    /** held regions, drawn under the tracked objects: lighter effect + dashed outline (see the class comment) */
    private fun drawHeld(frame: Bitmap, px: IntArray, a: FloatArray, own: ByteArray, hues: FloatArray, w: Int, h: Int, mode: Int) {
        when (mode) {
            REDACT -> {
                val block = maxOf(w / 40, 6)                   // half the tracked block size: lighter look, still unreadable
                val fine = scaled(frame, w / block, h / block, false, w, h)
                for (i in px.indices) { val v = a[i]; if (v > 0f) px[i] = mix(px[i], fine[i], v) }
            }
            RECOLOR -> {
                val hsv = FloatArray(3)
                for (i in px.indices) { val v = a[i]; if (v <= 0f) continue
                    Color.colorToHSV(px[i], hsv); hsv[0] = hues[own[i].toInt()]; hsv[1] = maxOf(hsv[1], 0.4f); px[i] = mix(px[i], Color.HSVToColor(hsv), 0.6f * v) }
            }
            OUTLINE -> for (i in px.indices) { val v = a[i]; if (v > 0f) px[i] = mix(px[i], 0xFF000000.toInt() or PALETTE[own[i].toInt() % PALETTE.size], 0.2f * v) }
        }
        // dashed outline on the region border (a crosses 0.5), about w/240 px thick
        val r = maxOf(w / 240, 2); val dash = maxOf(w / 60, 6); val white = 0xFFFFFFFF.toInt()
        for (y in r until h - r) for (x in r until w - r) {
            val i = y * w + x; if (a[i] < 0.5f) continue
            if (a[i - r] >= 0.5f && a[i + r] >= 0.5f && a[i - r * w] >= 0.5f && a[i + r * w] >= 0.5f) continue
            if (((x + y) / dash) % 2 == 0) px[i] = mix(px[i], white, 0.85f)
        }
    }

    /** semi-transparent overlay for the live preview (outline mode): one colour per object, soft edge, covers exactly the [mw]x[mh] mask grid */
    fun outlineOverlay(masks: List<FloatArray>, mw: Int, mh: Int, held: BooleanArray? = null): Bitmap {
        val px = IntArray(mw * mh)
        for (y in 0 until mh) for (x in 0 until mw) {
            var best = -99f; var k = 0
            for (i in masks.indices) { val l = masks[i][y * 256 + x]; if (l > best) { best = l; k = i } }
            var a = (112f + 32f * best).coerceIn(0f, 176f).toInt()
            if (held != null && held.getOrElse(k) { false }) a = a / 3                    // held region: faint
            px[y * mw + x] = (a shl 24) or PALETTE[k % PALETTE.size]
        }
        return Bitmap.createBitmap(px, mw, mh, Bitmap.Config.ARGB_8888)
    }

    /** the frame shrunk to sw x sh (averaged) and stretched back to w x h (blocky if not [smoothBack]) as an int array */
    private fun scaled(frame: Bitmap, sw: Int, sh: Int, smoothBack: Boolean, w: Int, h: Int): IntArray {
        val small = Bitmap.createScaledBitmap(frame, maxOf(sw, 1), maxOf(sh, 1), true)
        val big = Bitmap.createScaledBitmap(small, w, h, smoothBack)
        val out = IntArray(w * h); big.getPixels(out, 0, w, 0, 0, w, h)
        small.recycle(); big.recycle()
        return out
    }

    private fun mix(base: Int, over: Int, a: Float): Int {
        val r = (Color.red(base) * (1 - a) + Color.red(over) * a).toInt()
        val g = (Color.green(base) * (1 - a) + Color.green(over) * a).toInt()
        val b = (Color.blue(base) * (1 - a) + Color.blue(over) * a).toInt()
        return Color.rgb(r, g, b)
    }
}
