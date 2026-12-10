# SweetSpot 50m Sentinel — Redmi Note 10 Pro (Snapdragon 732G)

Engineered specifically for the Xiaomi Redmi Note 10 Pro (`sweet`, SM7150-AC):
- **Stage 1 (ARM64 Rust NDK Zero-Copy Y-Plane Gate)**: `RustLumaGate.kt` + `rust_gate/src/lib.rs` reads only the `Y` plane direct ByteBuffer of CameraX `YUV_420_888` inside user-drawn ROIs with stride 4 (~0.25 ms on Kryo 470). Idle frames never wake the GPU or TFLite runtime.
- **Stage 2 (50m Tele-Crop TFLite)**: When persistent ROI motion fires, crops a native-resolution zoomed ROI patch around the moving cluster and classifies `person`, `vehicle`, or `animal` using `ssd_mobilenet_v2_320.tflite`.
- **Auto Hardware Delegate**: `HardwareDelegateManager.kt` benchmarks Adreno 618 `GpuDelegate`, Hexagon 688 `NnApiDelegate`, and Kryo 470 `XNNPACK` (4 threads) on first launch and locks in the lowest-latency backend.
- **Calibrated Profile Embedded**: `app/src/main/assets/sentinel_profile.json` contains the exact ROIs and Auto-Sensitivity thresholds calibrated in the web studio.
- **Instant APK Build Included**: Push this folder to a GitHub repo and run the included `.github/workflows/build-apk.yml` workflow to download `SweetSpot50mSentinel-RedmiNote10Pro.apk`, or run `./build_rust_and_apk.sh` locally with Android NDK + `cargo-ndk`.
