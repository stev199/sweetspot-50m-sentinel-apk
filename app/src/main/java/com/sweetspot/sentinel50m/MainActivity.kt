package com.sweetspot.sentinel50m

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.*
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var roiOverlay: RoiOverlayView
    private lateinit var hudStatus: TextView
    private lateinit var detector: TwoStage50mDetector
    private lateinit var delegateManager: HardwareDelegateManager
    private lateinit var pushDispatcher: PushAlertDispatcher

    private var interpreter: Interpreter? = null
    private var modelReport: BenchmarkReport? = null
    private var cocoLabels: List<String> = emptyList()
    private var videoCapture: VideoCapture<Recorder>? = null
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private var lastNotifyMs = 0L
    private var lastStage2Ms = 0L
    private var isArmed = true

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        if (granted[Manifest.permission.CAMERA] == true) {
            startCameraX()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        detector = TwoStage50mDetector()
        delegateManager = HardwareDelegateManager(this)
        pushDispatcher = PushAlertDispatcher(this)

        val container = FrameLayout(this)
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        roiOverlay = RoiOverlayView(this)
        loadProfileAndLabels()

        hudStatus = TextView(this).apply {
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.argb(185, 10, 13, 18))
            setPadding(24, 14, 24, 14)
            textSize = 12f
            text = "Initializing Snapdragon 732G..."
        }
        val hudParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            setMargins(24, 48, 24, 0)
        }

        val controlsBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(12, 8, 12, 8)
            setBackgroundColor(Color.argb(175, 10, 13, 18))
        }
        val drawBtn = Button(this).apply {
            text = "Draw ROI"
            setOnClickListener {
                roiOverlay.drawNewMode = !roiOverlay.drawNewMode
                text = if (roiOverlay.drawNewMode) "Drag Box" else "Draw ROI"
            }
        }
        val armBtn = Button(this).apply {
            text = "Armed"
            setOnClickListener {
                isArmed = !isArmed
                text = if (isArmed) "Armed" else "Standby"
            }
        }
        val sensBtn = Button(this).apply {
            text = "Sens ${detector.motionSensitivity}"
            setOnClickListener {
                detector.motionSensitivity = ((detector.motionSensitivity + 15) % 90).coerceAtLeast(25)
                text = "Sens ${detector.motionSensitivity}"
            }
        }
        controlsBar.addView(drawBtn)
        controlsBar.addView(armBtn)
        controlsBar.addView(sensBtn)

        val barParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            setMargins(16, 0, 16, 40)
        }

        val fullParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT
        )
        container.addView(previewView, fullParams)
        container.addView(roiOverlay, fullParams)
        container.addView(hudStatus, hudParams)
        container.addView(controlsBar, barParams)
        setContentView(container)

        analysisExecutor.execute {
            runCatching {
                val model = delegateManager.loadModelFile()
                val (interp, report) = delegateManager.buildFastestInterpreter(model, DelegateChoice.AUTO)
                interpreter = interp
                modelReport = report
                runOnUiThread {
                    hudStatus.text = "Ready · ${report.selected.name} · RustGate=${RustLumaGate.isNativeLoaded}"
                }
            }.onFailure { err ->
                runOnUiThread {
                    hudStatus.text = "Stage-1 Only (${err.message})"
                }
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCameraX()
        } else {
            val perms = if (Build.VERSION.SDK_INT >= 33) {
                arrayOf(Manifest.permission.CAMERA, Manifest.permission.POST_NOTIFICATIONS)
            } else {
                arrayOf(Manifest.permission.CAMERA)
            }
            permLauncher.launch(perms)
        }
    }

    private fun loadProfileAndLabels() {
        runCatching {
            cocoLabels = assets.open("labelmap.txt").bufferedReader().readLines()
        }
        runCatching {
            val raw = assets.open("sentinel_profile.json").bufferedReader().use { it.readText() }
            val json = JSONObject(raw)
            val arr = json.optJSONArray("rois") ?: return@runCatching
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                if (obj.optString("zoneType", "detect") == "ignore") continue
                val x = obj.optDouble("x", 0.25).toFloat()
                val y = obj.optDouble("y", 0.25).toFloat()
                val w = obj.optDouble("w", 0.5).toFloat()
                val h = obj.optDouble("h", 0.4).toFloat()
                roiOverlay.rois.add(
                    RoiZone(
                        id = obj.optString("id", "roi-$i"),
                        name = obj.optString("name", "Zone ${i + 1}"),
                        rect = RectF(x, y, x + w, y + h),
                        enabled = obj.optBoolean("enabled", true),
                        sensitivityMultiplier = obj.optDouble("sensitivityMultiplier", 1.0).toFloat()
                    )
                )
            }
        }
        if (roiOverlay.rois.isEmpty()) {
            roiOverlay.rois.add(RoiZone("roi-default", "50m Horizon", RectF(0.2f, 0.25f, 0.8f, 0.72f)))
        }
    }

    private fun saveSnapshotToGallery(bitmap: Bitmap, label: String) {
        runCatching {
            val cv = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "SweetSpot_${label}_${System.currentTimeMillis()}.jpg")
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/SweetSpotSentinel")
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv) ?: return
            contentResolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 88, out)
            }
        }
    }

    @OptIn(ExperimentalGetImage::class)
    private fun startCameraX() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }

            val recorder = Recorder.Builder()
                .setQualitySelector(QualitySelector.from(Quality.FHD))
                .build()
            videoCapture = VideoCapture.withOutput(recorder)

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(analysisExecutor) { proxy ->
                val mediaImage = proxy.image
                if (mediaImage != null && isArmed) {
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val triggers = detector.evaluateYPlaneGate(mediaImage, roiOverlay.rois)
                    val s1Ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f
                    val engineTag = if (RustLumaGate.isNativeLoaded) "Rust" else "Kotlin"

                    var s2Ms = 0f
                    var dets: List<NativeDetection> = emptyList()
                    val now = SystemClock.elapsedRealtime()
                    val interp = interpreter
                    val rep = modelReport

                    if (triggers.isNotEmpty() && interp != null && rep != null && now - lastStage2Ms >= 180L) {
                        lastStage2Ms = now
                        val t2 = SystemClock.elapsedRealtimeNanos()
                        val bmp = proxy.toBitmap()
                        dets = detector.runStage2Classifier(
                            interp,
                            rep.inputSize,
                            rep.isFloatInput,
                            cocoLabels,
                            bmp,
                            triggers.first()
                        )
                        s2Ms = (SystemClock.elapsedRealtimeNanos() - t2) / 1_000_000f

                        if (dets.isNotEmpty() && now - lastNotifyMs > 8000L) {
                            lastNotifyMs = now
                            val top = dets.maxBy { it.confidence }
                            saveSnapshotToGallery(bmp, top.rawLabel)
                            pushDispatcher.showLocalNotification(
                                "50m ${top.category.uppercase()} (${(top.confidence * 100).toInt()}%)",
                                "${top.rawLabel} detected in ${top.roiName}",
                                bmp
                            )
                        }
                    }

                    val backendTag = rep?.selected?.name ?: "NO_MODEL"
                    runOnUiThread {
                        roiOverlay.detections = dets
                        roiOverlay.invalidate()
                        hudStatus.text = String.format(
                            "S1(%s): %.2fms · S2(%s): %.1fms",
                            engineTag,
                            s1Ms,
                            backendTag,
                            s2Ms
                        )
                    }
                }
                proxy.close()
            }

            provider.unbindAll()
            runCatching {
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis,
                    videoCapture
                )
            }.onFailure {
                runCatching {
                    provider.unbindAll()
                    provider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        analysis
                    )
                }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.shutdown()
        interpreter?.close()
        delegateManager.close()
    }
}
