package com.tinyml.samlive

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View

/**
 * Draws the segmentation mask on top of the camera preview and turns taps into normalised image coordinates.
 * The preview is shown fit-centred, so the camera frame occupies [frameRect] inside this view.
 */
class MaskOverlayView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    /** called with (u, v) in 0..1 relative to the camera frame */
    var onTap: ((Float, Float) -> Unit)? = null

    @Volatile private var mask: Bitmap? = null
    @Volatile private var composite: Bitmap? = null     // processed camera frame (recolor / redact / spotlight); replaces the live preview while set
    private var frameW = 3
    private var frameH = 4
    private var tapU = -1f
    private var tapV = -1f
    private val frameRect = RectF()
    private val maskPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 5f; color = Color.WHITE }
    private val dot = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(255, 64, 64) }

    /** aspect ratio of the (rotated) camera frame the mask refers to */
    fun setFrameSize(w: Int, h: Int) { frameW = w; frameH = h }

    /** [validMask] covers exactly the camera frame (no padding) */
    fun setMask(validMask: Bitmap?) { mask = validMask; postInvalidate() }

    fun setComposite(frame: Bitmap?) { composite = frame; postInvalidate() }

    fun clear() { mask = null; composite = null; tapU = -1f; tapV = -1f; postInvalidate() }

    private fun updateFrameRect() {
        val s = minOf(width.toFloat() / frameW, height.toFloat() / frameH)
        val w = frameW * s; val h = frameH * s
        frameRect.set((width - w) / 2f, (height - h) / 2f, (width + w) / 2f, (height + h) / 2f)
    }

    override fun onDraw(canvas: Canvas) {
        updateFrameRect()
        val comp = composite
        if (comp != null) canvas.drawBitmap(comp, null, frameRect, maskPaint) else mask?.let { canvas.drawBitmap(it, null, frameRect, maskPaint) }
        if (tapU >= 0f && comp == null && mask == null) {
            val x = frameRect.left + tapU * frameRect.width(); val y = frameRect.top + tapV * frameRect.height()
            canvas.drawCircle(x, y, 22f, ring); canvas.drawCircle(x, y, 8f, dot)
        }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (e.action == MotionEvent.ACTION_DOWN) return true
        if (e.action == MotionEvent.ACTION_UP) {
            updateFrameRect()
            val u = (e.x - frameRect.left) / frameRect.width(); val v = (e.y - frameRect.top) / frameRect.height()
            if (u in 0f..1f && v in 0f..1f) { tapU = u; tapV = v; invalidate(); onTap?.invoke(u, v); performClick() }
            return true
        }
        return super.onTouchEvent(e)
    }

    override fun performClick(): Boolean = super.performClick()
}
