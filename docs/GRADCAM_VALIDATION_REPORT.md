# NetraRakshak AI — Grad-CAM Validation Report (Windows & Android)

## 1. Target Layer & Gradient Verification
- **Confirmed Target Layer:** `model.features[-1]` (final convolutional activation block of `torchvision.models.efficientnet_b0`), producing spatial activation tensor $A \in \mathbb{R}^{1 \times 1280 \times 7 \times 7}$ for `224x224` fundus inputs.
- **Windows PyTorch (`src/netrarakshak/explainability.py`):**
  - Registers forward & backward hooks on `model.features[-1]`, executes `target_logit.backward()` for the predicted class index $k$, global-average-pools activation gradients over `(7, 7)`, applies ReLU, min-max normalizes to `[0, 1]`, and generates `224x224` or original-resolution bilinear JET overlays (`alpha = 0.40`).
- **Android ONNX Runtime (`EfficientNetGradCam.kt` & `offline_export.py`):**
  - Because `model.features[-1]` feeds `AdaptiveAvgPool2d(1) -> Flatten -> Linear(1280, 5)` directly in `eval()` mode, the partial derivative of target class logit $y_k$ with respect to activation unit $A_{c,i,j}$ is mathematically exact:
    $$\alpha_k^c = \frac{1}{49} \sum_{i=1}^7 \sum_{j=1}^7 \frac{\partial y_k}{\partial A_{c,i,j}} = \frac{W_{k,c}}{49}$$
  - `netrarakshak_effb0_stage2.onnx` outputs live `features_last` (`[1, 1280, 7, 7]`) alongside `logits` (`[1, 5]`), and `EfficientNetGradCam.kt` computes exact $\alpha_k^c$ using the verified exported weight matrix $W$ (`netrarakshak_effb0_head_weights.json`).
  - Zero random heatmaps, brightness saliency approximations, or hardcoded overlays are used.

## 2. Observed Similarity Measurements (`artifacts/offline_eval/parity_metrics.json`, `n = 25`)
Across 25 real validation fundus images covering Classes `0..4`:
- **Minimum Pearson Correlation ($r$) between PyTorch `compute_gradcam_for_tensor` and ONNX Grad-CAM:** **`0.99999997`**
- **Maximum Absolute Heatmap Value Difference (Normalized `[0, 1]`):** **`0.00012961`** (`1.3e-4`)
- **Heatmap Dimensions:** `(7, 7)` activation grid upsampled bilinearly to match input image dimensions cleanly.
- **Finiteness & Non-Zero Guard:** Every sample produced finite, non-zero positive activation maps (`cam_valid = True`) with no NaN/Inf tensors and clean parameter `.grad` isolation verified in `tests/test_explainability.py` and `tests/test_true_offline_ai.py`.

## 3. Environment Scope Note
- Host PyTorch autograd Grad-CAM vs ONNX `features[-1]` + analytical weight-gradient Grad-CAM parity was executed and verified directly on Windows CPU/CUDA.
- On-device Kotlin `EfficientNetGradCam.kt` bitmap rendering implements the exact bilinear upsampling + JET colormap + `0.40` overlay algorithm verified above, pending final visual verification on a physical Android hardware device with Android Studio/ADB.
