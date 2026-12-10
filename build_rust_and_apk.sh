#!/usr/bin/env bash
set -euo pipefail

# Builds ARM64 Rust NDK JNI library for Redmi Note 10 Pro (Snapdragon 732G)
# and compiles app-debug.apk via Gradle.
cargo install cargo-ndk --locked || true
rustup target add aarch64-linux-android

cd rust_gate
cargo ndk -t arm64-v8a -o ../app/src/main/jniLibs build --release
cd ..

gradle assembleDebug
echo "Built APK: app/build/outputs/apk/debug/app-debug.apk"
