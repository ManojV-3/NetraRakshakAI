# Android Offline AI Screening Setup & Build Guide

## 1. Included Android Project Structure (`mobile/`)
- **Capacitor Wrapper:** `mobile/package.json`, `mobile/capacitor.config.json` (`webDir: "../src/netrarakshak/web/static"`)
- **Gradle Configuration:** `mobile/android/app/build.gradle` (`com.microsoft.onnxruntime:onnxruntime-android:1.20.0`, `androidx.work:work-runtime-ktx:2.9.1`)
- **Android Manifest:** `mobile/android/app/src/main/AndroidManifest.xml` (`android:allowBackup="false"` to protect sensitive local patient/image vaults)
- **Bundled Exported AI Assets (`mobile/android/app/src/main/assets/models/`):**
  - `netrarakshak_effb0_stage2.onnx` (`15.30 MB`, FP32, dual outputs `logits` + `features_last`)
  - `netrarakshak_effb2_stage1_binary.onnx` (`29.35 MB`, FP32, Stage-1 binary detector)
  - `netrarakshak_effb0_head_weights.json` (Linear `(5, 1280)` weights for exact Grad-CAM)
  - `offline_model_manifest.json`, `binary_screening_config.json`, `baseline_temperature.json`
- **Native Kotlin Inference & Storage Modules (`mobile/android/app/src/main/java/ai/netrarakshak/offline/`):**
  - `model/ModelManifestValidator.kt` — Validates asset SHA-256 & class mapping before inference.
  - `inference/Preprocessor.kt` — `square_crop`, `224x224` / `300x300` RGB resize, ImageNet normalization.
  - `inference/OnnxRetinalClassifier.kt` — Dual-model ONNX Runtime CPU inference + calibration + uncertainty/reliability + `[0.25, 0.48]` binary threshold logic.
  - `gradcam/EfficientNetGradCam.kt` — Exact live `features[-1]` activations + exported weight gradient Grad-CAM + JET overlay PNGs.
  - `quality/RetinalQualityAssessor.kt` — Heuristic focus/blur, exposure, contrast, FOV, and dimension checks.
  - `storage/OfflineScreeningStore.kt` — App-private `filesDir/offline_vault/` encrypted with Android KeyStore AES-256-GCM.
  - `reports/BilateralPdfGenerator.kt` — Native Android `PdfDocument` offline bilingual EN/KN report generator.
  - `sync/CloudSyncWorker.kt` — WorkManager background sync preserving offline AI results and model metadata.
  - `bridge/NetraRakshakOfflinePlugin.kt` & `MainActivity.kt` — Capacitor JavaScript bridge (`NRNativeBridge`).

## 2. Build & Device Installation Commands (Requires Android SDK + Gradle Host)
> **Host Environment Note:** Android SDK (`ANDROID_HOME`), Gradle, and ADB are not installed on the current Windows development host; run the commands below on a machine with Node.js, JDK 17+, and Android SDK 34 installed:

```bash
cd mobile
npm install
npx cap sync android
cd android
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## 3. Data Privacy & Android Backup Behaviour
- `android:allowBackup="false"` is configured in `AndroidManifest.xml` so Android Auto Backup / `adb backup` cannot export `filesDir/offline_vault/` or `offline_reports/` off-device.
- Encrypted files use `AndroidKeyStore` hardware/OS-backed AES-256-GCM keys with random per-file IVs and zero hardcoded secrets.
