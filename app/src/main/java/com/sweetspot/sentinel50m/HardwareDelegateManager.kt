package com.sweetspot.sentinel50m

import android.content.Context
import android.os.SystemClock
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

enum class DelegateChoice { AUTO, ADRENO_GPU, HEXAGON_NNAPI, KRYO_XNNPACK_CPU }

data class BenchmarkReport(
    val selected: DelegateChoice,
    val gpuMs: Float?,
    val nnapiMs: Float?,
    val cpuMs: Float,
    val inputSize: Int,
    val isFloatInput: Boolean
)

/**
 * Automatically benchmarks Snapdragon 732G compute backends on Redmi Note 10 Pro:
 * - Adreno 618 GPU Delegate
 * - Hexagon 688 DSP via NNAPI
 * - Kryo 470 4-thread XNNPACK CPU
 */
class HardwareDelegateManager(private val context: Context) {

    private var gpuDelegate: GpuDelegate? = null
    private var nnapiDelegate: NnApiDelegate? = null

    fun loadModelFile(assetName: String = "ssd_mobilenet_v2_320.tflite"): MappedByteBuffer {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { input ->
            return input.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    fun buildFastestInterpreter(
        modelBuffer: MappedByteBuffer,
        preference: DelegateChoice = DelegateChoice.AUTO
    ): Pair<Interpreter, BenchmarkReport> {
        val compat = CompatibilityList()
        var detectedSize = 300
        var detectedFloat = false

        fun measure(options: Interpreter.Options, tempCleanup: (() -> Unit)? = null): Float? {
            var interp: Interpreter? = null
            return try {
                val created = Interpreter(modelBuffer, options)
                interp = created
                val inTensor = created.getInputTensor(0)
                val shape = inTensor.shape()
                val h = if (shape.size >= 3) shape[1] else 300
                val w = if (shape.size >= 3) shape[2] else 300
                val isFloat = inTensor.dataType() == DataType.FLOAT32
                detectedSize = h
                detectedFloat = isFloat

                val bytesPerPixel = if (isFloat) 12 else 3
                val dummyInput = ByteBuffer.allocateDirect(h * w * bytesPerPixel).order(ByteOrder.nativeOrder())

                val numBoxes = created.getOutputTensor(0).shape().getOrElse(1) { 10 }
                val out0 = Array(1) { Array(numBoxes) { FloatArray(4) } }
                val out1 = Array(1) { FloatArray(numBoxes) }
                val out2 = Array(1) { FloatArray(numBoxes) }
                val out3 = FloatArray(1)
                val outputs = mapOf(0 to out0, 1 to out1, 2 to out2, 3 to out3)
                created.runForMultipleInputsOutputs(arrayOf(dummyInput), outputs)
                val t0 = SystemClock.elapsedRealtimeNanos()
                repeat(3) {
                    dummyInput.rewind()
                    created.runForMultipleInputsOutputs(arrayOf(dummyInput), outputs)
                }
                (SystemClock.elapsedRealtimeNanos() - t0) / 3_000_000f
            } catch (_: Throwable) {
                null
            } finally {
                interp?.close()
                tempCleanup?.invoke()
            }
        }

        val cpuMs = measure(Interpreter.Options().apply {
            setNumThreads(4)
            setUseXNNPACK(true)
        }) ?: 45f

        var gpuMs: Float? = null
        if (compat.isDelegateSupportedOnThisDevice &&
            (preference == DelegateChoice.AUTO || preference == DelegateChoice.ADRENO_GPU)
        ) {
            gpuMs = runCatching {
                val tempGpu = GpuDelegate(compat.bestOptionsForThisDevice)
                val gOpts = Interpreter.Options().apply { addDelegate(tempGpu) }
                measure(gOpts) { tempGpu.close() }
            }.getOrNull()
        }

        var nnapiMs: Float? = null
        if (preference == DelegateChoice.AUTO || preference == DelegateChoice.HEXAGON_NNAPI) {
            nnapiMs = runCatching {
                val nnOpts = NnApiDelegate.Options().apply {
                    executionPreference = NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED
                    allowFp16 = true
                    useNnapiCpu = false
                }
                val tempNnapi = NnApiDelegate(nnOpts)
                val nOpts = Interpreter.Options().apply { addDelegate(tempNnapi) }
                measure(nOpts) { tempNnapi.close() }
            }.getOrNull()
        }

        var chosen = when (preference) {
            DelegateChoice.ADRENO_GPU -> if (gpuMs != null) DelegateChoice.ADRENO_GPU else DelegateChoice.KRYO_XNNPACK_CPU
            DelegateChoice.HEXAGON_NNAPI -> if (nnapiMs != null) DelegateChoice.HEXAGON_NNAPI else DelegateChoice.KRYO_XNNPACK_CPU
            DelegateChoice.KRYO_XNNPACK_CPU -> DelegateChoice.KRYO_XNNPACK_CPU
            DelegateChoice.AUTO -> {
                val candidates = listOfNotNull(
                    gpuMs?.let { DelegateChoice.ADRENO_GPU to it },
                    nnapiMs?.let { DelegateChoice.HEXAGON_NNAPI to it },
                    DelegateChoice.KRYO_XNNPACK_CPU to cpuMs
                )
                candidates.minBy { it.second }.first
            }
        }

        val finalInterp = runCatching {
            val finalOpts = Interpreter.Options()
            when (chosen) {
                DelegateChoice.ADRENO_GPU -> {
                    gpuDelegate = GpuDelegate(compat.bestOptionsForThisDevice)
                    finalOpts.addDelegate(gpuDelegate)
                }
                DelegateChoice.HEXAGON_NNAPI -> {
                    val nnOpts = NnApiDelegate.Options().apply {
                        executionPreference = NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED
                        allowFp16 = true
                        useNnapiCpu = false
                    }
                    nnapiDelegate = NnApiDelegate(nnOpts)
                    finalOpts.addDelegate(nnapiDelegate)
                }
                else -> {
                    finalOpts.setNumThreads(4)
                    finalOpts.setUseXNNPACK(true)
                }
            }
            Interpreter(modelBuffer, finalOpts)
        }.getOrElse {
            chosen = DelegateChoice.KRYO_XNNPACK_CPU
            Interpreter(modelBuffer, Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            })
        }

        return finalInterp to BenchmarkReport(
            chosen,
            gpuMs,
            nnapiMs,
            cpuMs,
            detectedSize,
            detectedFloat
        )
    }

    fun close() {
        gpuDelegate?.close()
        nnapiDelegate?.close()
    }
}
