package com.sweetspot.sentinel50m

import java.nio.ByteBuffer

/**
 * JNI bridge into rust_gate/src/lib.rs (libsweetspot_rust_gate.so).
 * Gracefully falls back to Kotlin Y-plane gate when native .so isn't packaged yet.
 */
object RustLumaGate {
    val isNativeLoaded: Boolean = try {
        System.loadLibrary("sweetspot_rust_gate")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    external fun evaluateRoiDelta(
        yPlane: ByteBuffer,
        bgBuf: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        rx0: Int,
        ry0: Int,
        rx1: Int,
        ry1: Int,
        thresh: Float
    ): Int
}
