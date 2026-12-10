package com.sweetspot.sentinel50m

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Interactive touch-and-drag Multi-ROI overlay for Redmi Note 10 Pro AMOLED screen.
 * Supports creating, moving, resizing ROIs and rendering live Stage-2 detections.
 */
class RoiOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    val rois = mutableListOf<RoiZone>()
    var detections: List<NativeDetection> = emptyList()
    var drawNewMode = false
    private var selectedId: String? = null
    private var dragMode = 0 // 0=none, 1=move, 2=resizeBR, 3=create
    private var startX = 0f
    private var startY = 0f
    private var origRect = RectF()
    private var draftRect: RectF? = null

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f
        color = Color.parseColor("#F59E0B")
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(32, 245, 158, 11)
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.WHITE
    }
    private val detStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val detTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        typeface = Typeface.MONOSPACE
    }
    private val detBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(200, 10, 13, 18)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for (roi in rois) {
            val r = RectF(
                roi.rect.left * width,
                roi.rect.top * height,
                roi.rect.right * width,
                roi.rect.bottom * height
            )
            canvas.drawRect(r, fillPaint)
            canvas.drawRect(r, strokePaint)
            if (roi.id == selectedId) {
                canvas.drawCircle(r.right, r.bottom, 18f, handlePaint)
            }
        }
        for (det in detections) {
            val r = RectF(
                det.box.left * width,
                det.box.top * height,
                det.box.right * width,
                det.box.bottom * height
            )
            detStrokePaint.color = when (det.category) {
                "person" -> Color.parseColor("#F43F5E")
                "vehicle" -> Color.parseColor("#F59E0B")
                else -> Color.parseColor("#10B981")
            }
            canvas.drawRect(r, detStrokePaint)
            val label = "${det.rawLabel.uppercase()} ${(det.confidence * 100).toInt()}%"
            val tw = detTextPaint.measureText(label)
            canvas.drawRect(r.left, max(0f, r.top - 46f), r.left + tw + 20f, max(46f, r.top), detBgPaint)
            canvas.drawText(label, r.left + 10f, max(36f, r.top - 12f), detTextPaint)
        }
        draftRect?.let {
            canvas.drawRect(it, fillPaint)
            canvas.drawRect(it, strokePaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val nx = (event.x / max(1, width)).coerceIn(0f, 1f)
        val ny = (event.y / max(1, height)).coerceIn(0f, 1f)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                startX = nx; startY = ny
                if (drawNewMode) {
                    dragMode = 3
                    draftRect = RectF(event.x, event.y, event.x, event.y)
                    return true
                }
                val hit = rois.lastOrNull { it.rect.contains(nx, ny) }
                if (hit != null) {
                    selectedId = hit.id
                    origRect = RectF(hit.rect)
                    val cornerDist = hypot(
                        (event.x - hit.rect.right * width).toDouble(),
                        (event.y - hit.rect.bottom * height).toDouble()
                    )
                    dragMode = if (cornerDist < 54.0) 2 else 1
                    invalidate()
                    return true
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragMode == 3) {
                    draftRect = RectF(
                        min(startX * width, event.x),
                        min(startY * height, event.y),
                        max(startX * width, event.x),
                        max(startY * height, event.y)
                    )
                    invalidate()
                    return true
                }
                val idx = rois.indexOfFirst { it.id == selectedId }
                if (idx >= 0) {
                    val target = rois[idx]
                    val dx = nx - startX
                    val dy = ny - startY
                    val updated = if (dragMode == 1) {
                        val w = origRect.width()
                        val h = origRect.height()
                        val l = (origRect.left + dx).coerceIn(0f, 1f - w)
                        val t = (origRect.top + dy).coerceIn(0f, 1f - h)
                        RectF(l, t, l + w, t + h)
                    } else {
                        RectF(
                            origRect.left,
                            origRect.top,
                            (origRect.right + dx).coerceIn(origRect.left + 0.08f, 1f),
                            (origRect.bottom + dy).coerceIn(origRect.top + 0.08f, 1f)
                        )
                    }
                    rois[idx] = target.copy(rect = updated)
                    invalidate()
                    return true
                }
            }
            MotionEvent.ACTION_UP -> {
                if (dragMode == 3 && draftRect != null) {
                    val dr = draftRect!!
                    if (dr.width() > 36 && dr.height() > 36) {
                        val newRoi = RoiZone(
                            id = "roi-${System.currentTimeMillis()}",
                            name = "Zone ${rois.size + 1}",
                            rect = RectF(dr.left / width, dr.top / height, dr.right / width, dr.bottom / height)
                        )
                        rois.add(newRoi)
                        selectedId = newRoi.id
                    }
                    draftRect = null
                    drawNewMode = false
                }
                dragMode = 0
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
