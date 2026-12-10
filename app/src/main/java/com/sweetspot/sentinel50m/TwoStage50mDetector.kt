package com.sweetspot.sentinel50m

import android.graphics.Bitmap
import android.graphics.RectF
import android.media.Image
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class RoiZone(
    val id: String,
    val name: String,
    val rect: RectF,
    val enabled: Boolean = true,
    val detectPerson: Boolean = true,
    val detectVehicle: Boolean = true,
    val detectAnimal: Boolean = true,
    val sensitivityMultiplier: Float = 1.0f
)

data class MotionTrigger(
    val roi: RoiZone,
    val blobRect: RectF,
    val energy: Float,
    val usedRustNative: Boolean
)

data class NativeDetection(
    val roiName: String,
    val category: String,
    val rawLabel: String,
    val confidence: Float,
    val box: RectF
)

/**
 * Stage 1: Uses ARM64 Rust NDK JNI (RustLumaGate) when compiled, reading ONLY the Y-plane
 * direct ByteBuffer of CameraX YUV_420_888 inside enabled ROIs (~0.25ms on Redmi Note 10 Pro).
 * Stage 2: Crops a zoomed ROI patch and classifies person/vehicle/animal via TFLite.
 */
class TwoStage50mDetector(
    var motionSensitivity: Int = 54,
    var minBlobAreaPct: Float = 0.14f,
    var persistenceFrames: Int = 3
) {
    private var bgGrid: FloatArray? = null
    private var bgDirectBuf: ByteBuffer? = null
    private val roiStreak = mutableMapOf<String, Int>()
    private val stride = 4

    fun resetBackground() {
        bgGrid = null
        bgDirectBuf = null
        roiStreak.clear()
    }

    fun evaluateYPlaneGate(image: Image, rois: List<RoiZone>): List<MotionTrigger> {
        val yPlane = image.planes[0]
        val yBuf = yPlane.buffer
        val rowStride = yPlane.rowStride
        val pixelStride = yPlane.pixelStride
        val w = image.width
        val h = image.height
        val gw = w / stride
        val gh = h / stride
        val gridSize = gw * gh

        val canUseRust = RustLumaGate.isNativeLoaded && pixelStride == 1 && yBuf.isDirect
        if (canUseRust) {
            if (bgDirectBuf == null || bgDirectBuf?.capacity() != gridSize) {
                val initBuf = ByteBuffer.allocateDirect(gridSize)
                for (gy in 0 until gh) {
                    val py = gy * stride
                    for (gx in 0 until gw) {
                        val px = gx * stride
                        initBuf.put(gy * gw + gx, yBuf.get(py * rowStride + px))
                    }
                }
                bgDirectBuf = initBuf
                return emptyList()
            }

            val directBg = bgDirectBuf!!
            val baseThresh = max(6f, 44f - motionSensitivity * 0.37f)
            val triggers = mutableListOf<MotionTrigger>()

            for (roi in rois.filter { it.enabled }) {
                val thresh = max(5f, baseThresh / max(0.5f, roi.sensitivityMultiplier))
                val active = RustLumaGate.evaluateRoiDelta(
                    yBuf,
                    directBg,
                    w,
                    h,
                    rowStride,
                    (roi.rect.left * w).toInt(),
                    (roi.rect.top * h).toInt(),
                    (roi.rect.right * w).toInt(),
                    (roi.rect.bottom * h).toInt(),
                    thresh
                )
                val areaPct = (active.toFloat() / gridSize) * 100f
                if (areaPct >= minBlobAreaPct && active >= 4) {
                    val streak = (roiStreak[roi.id] ?: 0) + 1
                    roiStreak[roi.id] = streak
                    if (streak >= persistenceFrames) {
                        triggers.add(MotionTrigger(roi, RectF(roi.rect), min(100f, areaPct * 20f), true))
                    }
                } else {
                    roiStreak[roi.id] = 0
                }
            }
            return triggers
        }

        if (bgGrid == null || bgGrid?.size != gridSize) {
            val init = FloatArray(gridSize)
            for (gy in 0 until gh) {
                val py = gy * stride
                for (gx in 0 until gw) {
                    val px = gx * stride
                    val idx = py * rowStride + px * pixelStride
                    init[gy * gw + gx] = (yBuf.get(idx).toInt() and 0xFF).toFloat()
                }
            }
            bgGrid = init
            return emptyList()
        }

        val bg = bgGrid!!
        val baseThresh = max(6f, 44f - motionSensitivity * 0.37f)
        val triggers = mutableListOf<MotionTrigger>()

        for (roi in rois.filter { it.enabled }) {
            val x0 = max(0, (roi.rect.left * gw).toInt())
            val y0 = max(0, (roi.rect.top * gh).toInt())
            val x1 = min(gw - 1, (roi.rect.right * gw).toInt())
            val y1 = min(gh - 1, (roi.rect.bottom * gh).toInt())
            val thresh = max(5f, baseThresh / max(0.5f, roi.sensitivityMultiplier))

            var active = 0
            var minX = x1; var minY = y1; var maxX = x0; var maxY = y0
            var deltaSum = 0f

            for (gy in y0..y1) {
                val py = gy * stride
                for (gx in x0..x1) {
                    val gxIdx = gy * gw + gx
                    val luma = (yBuf.get(py * rowStride + gx * pixelStride).toInt() and 0xFF).toFloat()
                    val delta = abs(luma - bg[gxIdx])
                    if (delta > thresh) {
                        active++
                        deltaSum += delta
                        if (gx < minX) minX = gx
                        if (gx > maxX) maxX = gx
                        if (gy < minY) minY = gy
                        if (gy > maxY) maxY = gy
                        bg[gxIdx] = bg[gxIdx] * 0.992f + luma * 0.008f
                    } else {
                        bg[gxIdx] = bg[gxIdx] * 0.94f + luma * 0.06f
                    }
                }
            }

            val areaPct = (active.toFloat() / gridSize) * 100f
            if (areaPct >= minBlobAreaPct && active >= 4 && maxX > minX && maxY > minY) {
                val streak = (roiStreak[roi.id] ?: 0) + 1
                roiStreak[roi.id] = streak
                if (streak >= persistenceFrames) {
                    val blob = RectF(
                        minX.toFloat() / gw,
                        minY.toFloat() / gh,
                        (maxX + 1).toFloat() / gw,
                        (maxY + 1).toFloat() / gh
                    )
                    triggers.add(MotionTrigger(roi, blob, deltaSum / max(1, active), false))
                }
            } else {
                roiStreak[roi.id] = 0
            }
        }
        return triggers
    }

    fun runStage2Classifier(
        interpreter: Interpreter,
        inputSize: Int,
        isFloatInput: Boolean,
        labels: List<String>,
        frameBitmap: Bitmap,
        trigger: MotionTrigger,
        minConfidence: Float = 0.52f
    ): List<NativeDetection> {
        val w = frameBitmap.width
        val h = frameBitmap.height
        val cx = trigger.blobRect.centerX() * w
        val cy = trigger.blobRect.centerY() * h
        val span = max(trigger.roi.rect.width() * w, trigger.roi.rect.height() * h) / 1.35f
        val size = min(min(w, h), max(64, span.toInt())).coerceAtLeast(1)
        val left = max(0, min(w - size, (cx - size / 2f).toInt()))
        val top = max(0, min(h - size, (cy - size / 2f).toInt()))

        val patch = Bitmap.createBitmap(frameBitmap, left, top, size, size)
        val scaled = Bitmap.createScaledBitmap(patch, inputSize, inputSize, true)

        val pixels = IntArray(inputSize * inputSize)
        scaled.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        val bytesPerChannel = if (isFloatInput) 4 else 1
        val inputBuf = ByteBuffer.allocateDirect(inputSize * inputSize * 3 * bytesPerChannel)
            .order(ByteOrder.nativeOrder())

        for (p in pixels) {
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            if (isFloatInput) {
                inputBuf.putFloat((r - 127.5f) / 127.5f)
                inputBuf.putFloat((g - 127.5f) / 127.5f)
                inputBuf.putFloat((b - 127.5f) / 127.5f)
            } else {
                inputBuf.put(r.toByte())
                inputBuf.put(g.toByte())
                inputBuf.put(b.toByte())
            }
        }
        inputBuf.rewind()

        val numBoxes = interpreter.getOutputTensor(0).shape().getOrElse(1) { 10 }
        val boxes = Array(1) { Array(numBoxes) { FloatArray(4) } }
        val classes = Array(1) { FloatArray(numBoxes) }
        val scores = Array(1) { FloatArray(numBoxes) }
        val count = FloatArray(1)
        val outputs = mapOf(0 to boxes, 1 to classes, 2 to scores, 3 to count)
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuf), outputs)

        val detections = mutableListOf<NativeDetection>()
        val labelOffset = if (labels.firstOrNull()?.startsWith("?") == true) 1 else 0
        val n = min(numBoxes, count[0].toInt().coerceAtLeast(numBoxes))
        for (i in 0 until n) {
            val score = scores[0][i]
            if (score < minConfidence) continue
            val clsIdx = classes[0][i].toInt()
            val rawLabel = labels.getOrElse(clsIdx + labelOffset) { "object" }.trim().lowercase()
            val category = when (rawLabel) {
                "person" -> if (trigger.roi.detectPerson) "person" else null
                "car", "truck", "bus", "motorcycle", "bicycle", "train" ->
                    if (trigger.roi.detectVehicle) "vehicle" else null
                "dog", "cat", "bird", "horse", "sheep", "cow", "bear" ->
                    if (trigger.roi.detectAnimal) "animal" else null
                else -> null
            } ?: continue

            val b = boxes[0][i]
            val bx0 = (left + b[1].coerceIn(0f, 1f) * size) / w
            val by0 = (top + b[0].coerceIn(0f, 1f) * size) / h
            val bx1 = (left + b[3].coerceIn(0f, 1f) * size) / w
            val by1 = (top + b[2].coerceIn(0f, 1f) * size) / h

            detections.add(
                NativeDetection(
                    roiName = trigger.roi.name,
                    category = category,
                    rawLabel = rawLabel,
                    confidence = score,
                    box = RectF(bx0, by0, bx1, by1)
                )
            )
        }
        return detections
    }
}
