# NetraRakshak AI — Model Parity & Validation Report

All parity comparisons were executed on **25 real APTOS 2019 validation images** from `data/processed/val.csv` (**5 samples per class across Classes `0..4`**). `data/processed/test.csv` remained untouched and isolated throughout validation and threshold checks.

Source artifact: `artifacts/offline_eval/parity_metrics.json`

## 1. Reference PyTorch Model vs Exported ONNX Runtime (`CPUExecutionProvider`)

| Metric | Measured Result (`n = 25`, 5/class) | Notes |
| --- | ---: | --- |
| **Five-Class Top-1 Prediction Agreement** | **`100.0%` (`25/25`)** | Zero prediction flips |
| **Class 0 (`No DR`) Agreement** | `5/5` (`100%`) | Preserved |
| **Class 1 (`Mild NPDR`) Agreement** | `5/5` (`100%`) | Preserved |
| **Class 2 (`Moderate NPDR`) Agreement** | `5/5` (`100%`) | Preserved |
| **Class 3 (`Severe NPDR`) Agreement** | `5/5` (`100%`) | Preserved minority recall |
| **Class 4 (`Proliferative DR`) Agreement** | `5/5` (`100%`) | Preserved minority recall |
| **Max Absolute Logit Difference (ONNX vs PyTorch)** | `0.00016999` | Well below `5e-4` tolerance |
| **Max Absolute Logit Difference (TorchScript vs PyTorch)** | `0.0` | Exact FP32 match |
| **Max Absolute Softmax Probability Difference** | `0.0000153` (`1.53e-5`) | FP32 numerical tolerance |
| **Mean Absolute Softmax Probability Difference** | `0.00000122` (`1.22e-6`) | FP32 numerical tolerance |
| **Max Calibrated Probability Diff (`T = 0.686791`)** | `0.00001032` (`1.032e-5`) | Exact calibration match |
| **Stage-1 Binary EfficientNet-B2 Prob Diff** | `0.00000758` (`7.58e-6`) | Validated `[0.25, 0.48]` thresholds preserved |

## 2. Exported Artifact Inventory & Sizes
- Original preserved checkpoints (unmodified):
  - `models/best_model.pt` (`25,460,015` bytes, SHA-256 `1332ec2b9ec3ba524eef9c87887cb38d6f9b2f821bbb9dd85b05bd6ece5aadeb`)
  - `artifacts/experiments/phase9_bin_effb2_sqcrop_300/checkpoint.pt` (`31,266,957` bytes, SHA-256 `84783ce9c551270a542a2465f76aa7eb73a3daeb5f85c5b225e9a6b1eab75a2f`)
- Android ONNX exports (`mobile/android/app/src/main/assets/models/`):
  - `netrarakshak_effb0_stage2.onnx` (`15.30 MB`, FP32, dual outputs `logits` + `features_last`)
  - `netrarakshak_effb2_stage1_binary.onnx` (`29.35 MB`, FP32, Stage-1 binary logit)
  - `netrarakshak_effb0_head_weights.json` (Linear `(5, 1280)` weights for exact Grad-CAM)
- Windows offline vs online endpoint (`POST /api/offline/predict-bilateral` vs `POST /api/predict-bilateral`):
  - Verified identical predicted classes and matching binary DR percentages in `tests/test_true_offline_ai.py`.

## 3. Quantization Policy
FP32 weights are retained on both Windows and Android. No INT8 post-training quantization was applied, avoiding potential degradation on minority DR stages (`Severe NPDR` and `Proliferative DR`).
