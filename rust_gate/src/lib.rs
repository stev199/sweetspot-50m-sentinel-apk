use jni::objects::{JByteBuffer, JClass};
use jni::sys::{jfloat, jint};
use jni::JNIEnv;

/// Zero-copy ARM64 Rust Stage-1 Y-plane luma gate for Redmi Note 10 Pro (aarch64-linux-android).
/// Compiles via cargo-ndk to app/src/main/jniLibs/arm64-v8a/libsweetspot_rust_gate.so (~0.25ms/frame).
#[no_mangle]
pub extern "system" fn Java_com_sweetspot_sentinel50m_RustLumaGate_evaluateRoiDelta(
    env: JNIEnv,
    _class: JClass,
    y_plane: JByteBuffer,
    bg_buf: JByteBuffer,
    width: jint,
    height: jint,
    row_stride: jint,
    rx0: jint,
    ry0: jint,
    rx1: jint,
    ry1: jint,
    thresh: jfloat,
) -> jint {
    let Ok(y_ptr) = env.get_direct_buffer_address(&y_plane) else { return 0; };
    let Ok(y_len) = env.get_direct_buffer_capacity(&y_plane) else { return 0; };
    let Ok(bg_ptr) = env.get_direct_buffer_address(&bg_buf) else { return 0; };
    let Ok(bg_len) = env.get_direct_buffer_capacity(&bg_buf) else { return 0; };

    let y_slice = unsafe { std::slice::from_raw_parts(y_ptr, y_len) };
    let bg_slice = unsafe { std::slice::from_raw_parts_mut(bg_ptr, bg_len) };

    let stride = 4i32;
    let mut active_pixels: i32 = 0;
    let mut y = ry0.max(0);
    while y < ry1.min(height) {
        let row_off = (y * row_stride) as usize;
        let bg_row = ((y / stride) * (width / stride)) as usize;
        let mut x = rx0.max(0);
        while x < rx1.min(width) {
            let y_idx = row_off + x as usize;
            let bg_idx = bg_row + (x / stride) as usize;
            if y_idx < y_slice.len() && bg_idx < bg_slice.len() {
                let luma = y_slice[y_idx] as f32;
                let bg = bg_slice[bg_idx] as f32;
                let delta = (luma - bg).abs();
                if delta > thresh {
                    active_pixels += 1;
                    bg_slice[bg_idx] = (bg * 0.992 + luma * 0.008) as u8;
                } else {
                    bg_slice[bg_idx] = (bg * 0.92 + luma * 0.08) as u8;
                }
            }
            x += stride;
        }
        y += stride;
    }
    active_pixels
}
