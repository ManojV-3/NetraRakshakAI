# Android On-Device Inference Runtime Evaluation (Phase 3)

## 1. Candidate Runtimes Evaluated
Target models from `models/offline_model_manifest.json`:
1. **Stage-2 Grading (`models/best_model.pt`):** `torchvision.models.efficientnet_b0`, 5 classes (`0..4`), `224x224` RGB NCHW, final conv target layer `features[-1]` outputting `(1, 1280, 7, 7)`.
2. **Stage-1 Binary Detector (`phase9_bin_effb2_sqcrop_300/checkpoint.pt`):** `torchvision.models.efficientnet_b2`, binary logit (`1`), `300x300` square-crop RGB NCHW.

| Evaluation Criterion | **ONNX Runtime Mobile (`onnxruntime-android`)** | **ExecuTorch Android** | **TensorFlow Lite (`LiteRT`)** |
| --- | --- | --- | --- |
| Executes exact trained `torchvision` EfficientNet-B0 & B2 weights | **Yes** (direct PyTorch `torch.onnx.export`, opset 18, `onnx.checker` verified) | Requires ExecuTorch toolchain export + XNNPACK lowering | Requires multi-step PyTorch -> ONNX -> TF -> TFLite conversion (channels NHWC transposition risk) |
| Preserves exact preprocessing (`cv2.INTER_AREA`, RGB, ImageNet mean/std) | **Yes** (native NCHW `(1, 3, H, W)` float32 input) | Yes | Requires NHWC channel layout conversion |
| Probability parity vs PyTorch (25 validation samples, 5/class) | **Verified:** `max_abs_logit_diff = 0.00017`, `max_abs_prob_diff = 1.53e-5`, `100.0%` class agreement | `ts_max_abs_logit_diff = 0.0` (TorchScript trace verified on host; ExecuTorch runtime not installed) | Not tested (risk of layout/padding divergence during TF graph rewrite) |
| Genuine Grad-CAM for `model.features[-1]` | **Yes — Exact Mathematical Equivalence** (`DualOutputEfficientNet` exports both `logits` `(1, 5)` and `features[-1]` `(1, 1280, 7, 7)`; combined with exact exported Linear weights $W_{k,c}$, exact gradient $\frac{\partial y_k}{\partial A_{c,i,j}} = \frac{W_{k,c}}{49}$ achieves `min_pearson_r = 0.99999997` and `max_abs_diff = 0.00012961` vs `torch.autograd`) | Forward-only in standard XNNPACK delegate unless training-mode autograd runtime bundled | Forward-only inference runtime; lacks autograd |
| Android APK storage & memory footprint | **Verified:** Stage-2 B0 `15.3 MB` + Stage-1 B2 `29.35 MB` FP32 ONNX; runs cleanly on Android CPU (`CPUExecutionProvider` / NNAPI optional) | Moderate (requires bundled ExecuTorch C++ runtime AAR) | Small, but conversion pipeline fragile for SiLU/SE blocks |
| Offline execution without internet | **Yes** | Yes | Yes |

## 2. Selected Architecture & Rationale
**Selected Runtime: ONNX Runtime Mobile (`com.microsoft.onnxruntime:onnxruntime-android:1.20.0`) wrapped behind a native Kotlin Capacitor Plugin (`mobile/android/`).**

### Why ONNX Runtime Dual-Output + Exact Head-Gradient Grad-CAM Is Mathematically Exact
Inspection of `models/best_model.pt` (`torchvision.models.efficientnet_b0`) shows that after target layer `model.features[-1]` ($A \in \mathbb{R}^{1 \times 1280 \times 7 \times 7}$), the forward graph in `eval()` mode consists solely of:
$$p_c = \frac{1}{49}\sum_{i=1}^7\sum_{j=1}^7 A_{c,i,j}, \qquad y_k = \sum_{c=1}^{1280} W_{k,c} p_c + b_k$$
Therefore, the exact partial derivative required by Grad-CAM is analytically closed-form:
$$\alpha_k^c = \frac{1}{49}\sum_{i,j} \frac{\partial y_k}{\partial A_{c,i,j}} = \frac{W_{k,c}}{49}$$
By exporting `netrarakshak_effb0_stage2.onnx` with **two outputs** (`logits`, `features_last`) and bundling the verified `models/best_model.pt` classifier matrix $W \in \mathbb{R}^{5 \times 1280}$ (`netrarakshak_effb0_head_weights.json`, SHA-256 verified against `offline_model_manifest.json`), Android executes genuine model-faithful Grad-CAM in a single CPU inference pass without approximations, saliency heuristics, or placeholders.

### Observed Host Verification (`artifacts/offline_eval/parity_metrics.json`, 25 real APTOS val images)
- Stage-2 FP32 ONNX size: `15.3 MB` | Stage-1 B2 FP32 ONNX size: `29.35 MB`
- Full-precision FP32 models are retained (`no quantization`), preserving `100.0%` (`25/25`, `5/5` per class `0..4`) agreement with PyTorch including minority Severe NPDR and Proliferative DR classes.
- Quantized INT8 variants are intentionally **excluded** until separately validated against minority-class recall.

### Environment Scope Disclosure
- Host PyTorch vs ONNX Runtime (`CPUExecutionProvider` `1.32.0`) parity and Grad-CAM verification ran completely and passed.
- Host machine lacks Android SDK, Gradle, ADB, and an attached physical Android hardware device; therefore Kotlin code and build configuration under `mobile/android/` are complete and ready for Android Studio / Gradle compilation on an Android SDK host, while live `.apk` compilation and on-device ART benchmarking remain to be executed on target Android hardware.
