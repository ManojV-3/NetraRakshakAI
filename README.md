# NetraRakshak AI — Diabetic Retinopathy Screening Prototype

> **Clinical Safety Disclaimer:** NetraRakshak AI produces **AI screening outputs only – NOT a medical diagnosis**. This software is a research/hackathon prototype and has **not** undergone clinical validation. Softmax scores are uncalibrated model scores, not calibrated probabilities of clinical correctness. A `No DR` output does not guarantee the absence of ocular disease. Always seek a comprehensive eye examination from a qualified ophthalmologist regardless of the predicted category.

## Overview

NetraRakshak AI implements an end-to-end five-class Diabetic Retinopathy (DR) classification pipeline and live FastAPI web dashboard powered by **EfficientNet-B0** (ImageNet transfer learning) trained on the **APTOS 2019 Blindness Detection** dataset.

### Target Classes (ICDR 5-Grade Scale)

| Label | Category | Held-Out Test Support (`n=505`) | Test Recall |
| :---: | --- | ---: | ---: |
| `0` | No DR | `257` | `96.89%` |
| `1` | Mild NPDR | `49` | `51.02%` |
| `2` | Moderate NPDR | `133` | `72.93%` |
| `3` | Severe NPDR | `26` | `50.00%` |
| `4` | Proliferative DR | `40` | `25.00%` |

- **Validation (Epoch 17, `n=505`):** Accuracy `79.80%`, Macro-F1 `0.6143`
- **Held-Out Test (`n=505`):** Accuracy `78.02%`, Balanced Accuracy `59.17%`, Macro-F1 `0.5951`, Weighted-F1 `0.7710`, Quadratic Weighted Kappa `0.8331`

---

## Application & Project Architecture

```text
Built-A-Thon/
├── app.py                              # FastAPI/Uvicorn web launcher (127.0.0.1:8000)
├── acquire_data.py                     # CLI: APTOS/IDRiD dataset download & extraction
├── prepare_data.py                     # CLI: validation, deduplication & stratified splits
├── train.py                            # CLI: two-stage EfficientNet-B0 training
├── evaluate.py                         # CLI: held-out test set evaluation
├── predict.py                          # CLI: single-image screening inference
├── requirements.txt                    # Pinned Python dependencies
├── models/
│   └── best_model.pt                   # Best validation checkpoint (Epoch 17)
├── src/netrarakshak/
│   ├── config.py                       # Paths, DR classes, normalization & disclaimers
│   ├── quality_assessment.py           # CPU OpenCV technical image quality checks
│   ├── preprocessing.py                # OpenCV BGR->RGB + ImageNet normalization
│   ├── model.py                        # EfficientNet-B0 builder & class-weighted loss
│   ├── calibration.py                  # Validation-only temperature scaling & ECE/Brier
│   ├── explainability.py               # EfficientNet-B0 Grad-CAM + overlay rendering
│   ├── reliability.py                  # Confidence, entropy, margin & reliability layer
│   ├── train.py / evaluate.py / predict.py
│   └── web/
│       ├── app.py                      # FastAPI endpoints (single & bilateral screening, history DB, dashboard & PDF export)
│       ├── history_store.py            # SQLite screening history store (artifacts/screening_history.db; zero raw images stored)
│       ├── inference_service.py        # Thread-safe model loader, independent OS/OD inference, Grad-CAM & quality checks
│       ├── pdf_report.py               # In-memory single & bilateral ReportLab PDF reports with Grad-CAM & disclaimers
│       └── static/                     # Modern sidebar clinical dashboard & bilateral screening UI (HTML5/CSS3/JS)
└── tests/
    ├── test_pipeline.py                # Core ML pipeline unit & integration tests
    ├── test_quality_assessment.py      # Synthetic blur/exposure/contrast/FOV/invalid unit tests
    ├── test_optimization.py            # Phase 7 imbalance/augmentation & checkpoint consistency tests
    ├── test_explainability.py          # Phase 8 Grad-CAM, calibration, confidence & reliability tests
    ├── test_binary_detection.py        # Phase 9 binary DR detection & two-stage verification tests
    ├── test_web_app.py                 # FastAPI, live inference, quality integration, privacy & PDF tests
    └── test_bilateral_screening.py     # Bilateral OS/OD independence, history DB, dashboard & bilateral PDF tests
```

---

## 1. Installation & Environment Configuration

1. Create and activate a Python 3.11 virtual environment:
   ```powershell
   uv venv .venv --python 3.11.15
   .venv\Scripts\activate
   ```
2. Install PyTorch + Torchvision with CUDA 12.6 (tested on NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM):
   ```powershell
   uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```
3. Install all remaining dependencies (`opencv-python-headless`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pillow`, `kaggle`, `fastapi`, `uvicorn`, `python-multipart`, `reportlab`, `httpx`):
   ```powershell
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
4. Optional environment variables for the web server:
   - `NETRARAKSHAK_HOST` (default `127.0.0.1`)
   - `NETRARAKSHAK_PORT` (default `8000`)

---

## 2. Running the Live Web Application

### Start Backend & Frontend Together
FastAPI serves both the REST API (`/api/*`) and the static HTML5/CSS3/JS frontend (`/`):

```powershell
.venv\Scripts\python.exe app.py
```

Or run Uvicorn directly:

```powershell
.venv\Scripts\python.exe -m uvicorn src.netrarakshak.web.app:app --host 127.0.0.1 --port 8000
```

Then open in a browser:
- **Dashboard & Screening UI:** `http://127.0.0.1:8000/`
- **Health Check:** `http://127.0.0.1:8000/api/health`
- **Model Info & Metrics:** `http://127.0.0.1:8000/api/model-info`

### How to Upload & Interpret Results
1. Click **Start Screening** (or **Screening** in the top navigation bar).
2. Drag and drop or browse for a `.jpg`, `.jpeg`, or `.png` retinal fundus image (max `15 MB`).
3. Click **Run AI Screening**. The backend validates the file signature, converts to `224 × 224` RGB, runs `models/best_model.pt` in `eval()` + `torch.no_grad()` mode (CUDA if available, CPU fallback otherwise), deletes the temporary file immediately, and returns all five softmax scores.
4. Inspect the predicted category, horizontal five-class probability bars, and safety guidance, then optionally click **Download PDF Report**.
5. **Interpreting scores:** Softmax percentages are *uncalibrated* model confidence scores. Because held-out test recall is `50.0%` on Severe NPDR and `25.0%` on Proliferative DR, a low score or `No DR` output never replaces an ophthalmologist's examination.

---

## 3. ML Pipeline CLI Reference (Phases 1–4)

- **Dataset Preparation:** `.venv\Scripts\python.exe prepare_data.py --dataset aptos --verify-images --seed 42`
- **Training (RTX 3050 4 GB defaults: `batch_size=8`, `grad_accum_steps=2`, `num_workers=2`, FP16 AMP):**
  ```powershell
  .venv\Scripts\python.exe train.py --head-epochs 5 --finetune-epochs 15 --unfreeze-blocks 2
  ```
- **Held-Out Test Evaluation:** `.venv\Scripts\python.exe evaluate.py`
- **CLI Single-Image Prediction:** `.venv\Scripts\python.exe predict.py --image data\raw\aptos2019\test_images\0005cfc8afb6.png`
- **Automated Verification Tests:**
  ```powershell
  .venv\Scripts\python.exe -m unittest discover -s tests -v
  ```

---

## 4. Troubleshooting & Safety Limitations

- **`Model Unavailable` / `503` on `/api/predict`:** Confirm [best_model.pt](file:///c:/Users/Manoj%20V/OneDrive/Pictures/Desktop/Built-A-Thon/models/best_model.pt) exists and is readable.
- **`415` / `422` Upload Errors:** Ensure the file is an uncorrupted `.jpg`, `.jpeg`, or `.png` with valid magic bytes and dimensions between `32 × 32` and `12000 × 12000` px under `15 MB`.
- **CUDA Fallback:** If CUDA is unavailable or busy, inference automatically falls back to CPU without failing.
- **Privacy Guarantee:** Uploaded images are stored only in an ephemeral OS temp file during decoding and deleted in a `finally:` block immediately after inference; no patient data or filesystem paths are stored or returned.
- **Clinical Limitation:** Do not deploy for unsupervised clinical triage or diagnosis.

---

## 5. Retinal Image Quality Assessment (Phase 6)

Before running `EfficientNet-B0`, `POST /api/predict` decodes the original image on CPU and executes [quality_assessment.py](file:///c:/Users/Manoj%20V/OneDrive/Pictures/Desktop/Built-A-Thon/src/netrarakshak/quality_assessment.py) without allocating additional GPU VRAM:

### Metrics & Heuristic Thresholds (`QualityThresholds`)

| Check | Measured Signals | Default Heuristic Thresholds | Purpose |
| --- | --- | --- | --- |
| **Blur / Focus** | Foreground ROI Laplacian variance & Sobel Tenengrad energy (normalized `<= 640 px`) | `laplacian_var_min = 25.0`, `tenengrad_min = 45.0` | Flags soft-focus or motion-blurred images |
| **Brightness & Exposure** | ROI grayscale mean/median, `< 20` dark %, `> 240` bright %, quadrant std | `mean < 50` or `dark > 35%` (underexposed); `mean > 205` or `bright > 20%` (overexposed); `quadrant_std > 42` | Flags dark, washed-out, or unevenly illuminated captures |
| **Contrast** | ROI grayscale std, `P5–P95` range, `15×15` local contrast std | `std < 22.0` or `P5–P95 < 65.0` or `local_std < 2.5` | Flags flat/hazy captures with reduced vessel detail |
| **Field of View** | Foreground ratio (`gray >= 15`), dark border %, largest contour circularity & edge contact | `foreground_ratio < 0.22` (`black_border_pct > 78%`), `circularity < 0.45` | Flags excessive black borders, heavy cropping, or unclear fundus circle |
| **Dimensions & Validity** | OpenCV decode, width/height, channels, aspect ratio | `32–12000 px` (recommends `>= 224 px`), aspect ratio `<= 2.5` | Rejects corrupt/tiny images as `UNSUITABLE` (`HTTP 422`) |

### Quality Statuses & API Behavior
- **`GOOD`:** Heuristic technical checks passed; proceeds to inference.
- **`WARNING`:** Potential technical issue(s) detected; **does not block screening** — returns warnings + corrective recommendations alongside the 5-class EfficientNet-B0 scores.
- **`UNSUITABLE`:** Empty, unreadable, or out-of-bounds image; safely rejected (`HTTP 422`) without returning fabricated predictions.

### API Response Structure (`POST /api/predict`)
```json
{
  "prediction_id": "NR-...",
  "timestamp_utc": "2026-12-01T...",
  "image_dimensions": {"width": 1050, "height": 1050},
  "quality_assessment": {
    "status": "GOOD | WARNING",
    "processable": true,
    "processing_time_ms": 30.5,
    "disclaimer": "Technical image quality assessment != clinical image gradability...",
    "measurements": {"blur": {}, "brightness": {}, "contrast": {}, "field_of_view": {}, "dimensions": {}},
    "detected_issues": [],
    "recommendations": [],
    "warnings": [],
    "thresholds": {}
  },
  "predicted_class": 1,
  "predicted_label": "Mild NPDR",
  "confidence": 0.6086,
  "class_scores": [...],
  "disclaimer": "AI SCREENING OUTPUT ONLY — NOT A MEDICAL DIAGNOSIS..."
}
```

### Quality Limitations
- **Technical quality assessment != clinical image gradability.** A `GOOD` technical flag does not guarantee medical suitability, accurate lesion visibility, or correct DR grading, nor does a circular mask guarantee that an image is a retinal photograph.
- Thresholds are configurable engineering heuristics (never tuned on the held-out test split and not clinically validated).

### Running Verification Tests
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 6. Optimization Experiments & Configurable Checkpoints (Phase 7)

Controlled validation experiments (strictly on `train.csv` and `val.csv`) compared class-weighted Cross-Entropy (`exp0_baseline`), tempered `WeightedRandomSampler` (`exp1`), `FocalLoss` (`exp2`), effective-number weighting (`exp3`), and `300×300` resolution with conservative `RandomResizedCrop` augmentation (`exp4`, `exp5`). Results are stored under `artifacts/experiments/`.

- While `exp4_res300_weighted_ce_adv_aug` achieved the highest validation Macro-F1 (`0.6687` vs `0.6121` baseline), independent held-out test evaluation showed `models/best_model.pt` still generalized better on primary held-out criteria (`Macro-F1: 0.5951 vs 0.5742`, `Severe NPDR recall: 50.00% vs 42.31%`, `Accuracy: 78.02% vs 76.44%`). Therefore **`models/best_model.pt` is retained as the default checkpoint**.
- **Configurable checkpoint selection:**
  - Set `NETRARAKSHAK_CHECKPOINT=path\to\checkpoint.pt` before starting `app.py`, or
  - Inspect/switch registered checkpoints at runtime via `GET /api/checkpoints` and `POST /api/checkpoints/select` (automatically loads each checkpoint's embedded `preprocessing_config`, e.g., `224×224` vs `300×300`).
- **Re-run controlled experiments:**
  ```powershell
  .venv\Scripts\python.exe run_experiments.py --head-epochs 5 --finetune-epochs 15
  ```

---

## 7. Explainable AI, Prediction Confidence & Reliability Assessment (Phase 8)

NetraRakshak AI integrates **Grad-CAM Explainability**, **Validation-Only Temperature Calibration**, and a **Three-Tier Reliability & Abstention Layer** without altering trained weights, loading a second model instance, or touching the held-out test split during calibration:

### 1. Grad-CAM Visual Explanations ([explainability.py](file:///c:/Users/Manoj%20V/OneDrive/Pictures/Desktop/Built-A-Thon/src/netrarakshak/explainability.py))
- Hooks `model.features[-1]` (`Conv2dNormActivation`, yielding `7×7` maps at `224×224` and `10×10` maps at `300×300`) during a single forward+backward pass with model parameter `requires_grad=False`, keeping GPU VRAM usage minimal on the 4 GB RTX 3050 and removing all hooks inside `finally:`.
- Generates **Original**, **Grad-CAM Heatmap** (`COLORMAP_JET`), and **Overlay** (`alpha=0.42`) PNG images preserving the **exact uploaded dimensions**.
- **Grad-CAM Limitation:** Heatmaps reflect relative gradient contributions toward the predicted model score and **do not** represent clinical lesion segmentation or validated anatomical pathology localization.

### 2. Prediction Confidence, Uncertainty & Validation-Only Calibration ([calibration.py](file:///c:/Users/Manoj%20V/OneDrive/Pictures/Desktop/Built-A-Thon/src/netrarakshak/calibration.py))
- Fit exclusively on `data/processed/val.csv` (`n=505`; held-out `test.csv` never accessed):
  - **Baseline (`models/best_model.pt`) Optimal Temperature:** `T = 0.686791`
  - **Validation NLL:** `0.587562 -> 0.540086`
  - **Validation ECE (`15` bins):** `0.094981 -> 0.035642`
  - **Validation Multiclass Brier Score:** `0.297044 -> 0.283103`
- Saved separately to `artifacts/calibration/baseline_temperature.json`. Alternative checkpoints without a calibration file clearly report uncalibrated status. Neither raw softmax nor temperature-scaled scores are clinical probabilities.
- Computes **Max Score**, **Top-Two Class Margin**, **Shannon Entropy**, **Normalized Entropy** ($H / \ln 5$), **Uncertainty Indicator** (`Low` / `Moderate` / `High`), and **Confidence Category** (`Higher` / `Moderate` / `Lower model confidence`).
- Refitting validation calibration:
  ```powershell
  .venv\Scripts\python.exe -m src.netrarakshak.calibration --checkpoint models/best_model.pt --checkpoint-key baseline --output artifacts/calibration/baseline_temperature.json --cache-dir artifacts/cache_224
  ```

### 3. Reliability & Abstention Assessment ([reliability.py](file:///c:/Users/Manoj%20V/OneDrive/Pictures/Desktop/Built-A-Thon/src/netrarakshak/reliability.py))
Combines technical image quality (`quality_assessment`), confidence/entropy (`confidence_analysis`), and Grad-CAM validity into three explicit outcomes (`artifacts/calibration/reliability_thresholds.json`):
1. **`Prediction available` (`AVAILABLE`):** `GOOD` technical quality, `Higher model confidence` (`max_score >= 0.75`, `normalized_entropy <= 0.45`, `top_two_margin >= 0.40`), and valid Grad-CAM.
2. **`Prediction available with caution` (`CAUTION`):** `WARNING` image quality, `Moderate` or `Lower model confidence`, narrow class margin (`< 0.22`), elevated entropy (`> 0.65`), or flat Grad-CAM — preserves Severe NPDR and Proliferative DR predictions with explicit specialist guidance rather than blindly rejecting them.
3. **`Insufficient prediction reliability` (`INSUFFICIENT`):** `UNSUITABLE` technical quality, invalid/non-finite outputs, or near-uniform ambiguity (`normalized_entropy >= 0.88` AND `top_two_margin < 0.08` AND `max_score < 0.40`); recommends retaking imaging and consulting a qualified ophthalmologist.

---

## 8. Dedicated Binary DR Detection & Two-Stage Screening (Critical Accuracy Upgrade)

### Forensic Audit Findings
1. **Camera / Resolution Shortcut Bias:** In APTOS 2019 (`train+val`), `1050×1050` (`93.3% No DR`), `2048×1536` (`100% No DR`), and `819×614` (`97.0% No DR`) contrast sharply with `3216×2136` (`99.4% DR`) and `2416×1736` (`96.6% DR`). Resizing raw frames without border cropping allowed `models/best_model.pt` (`EfficientNet-B0`, `224×224`) to rely partially on camera framing/color cast, degrading under warm white-balance shift (`Specificity: 97.28% -> 91.83%`) and yielding `92.74%` sensitivity (`18` missed DR cases, `FNR = 7.26%`) on held-out test (`n=505`).
2. **Softmax Probability-Mass Splitting:** In five-class `argmax`, DR probability mass split across Classes `1..4` can allow `Class 0` to win even when `P(DR) = P(1)+P(2)+P(3)+P(4) >= 0.50` (`P(DR)>=0.50` on baseline recovers 2 held-out test FNs: `18 -> 16`, Sensitivity `93.55%`).

### Controlled Validation Experiments & Held-Out Test Comparison (`n = 505`; No DR = 257, DR = 248)

| Model / Pipeline | Sensitivity | Specificity | FNR (Missed DR) | FPR | Balanced Acc | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `EfficientNet-B0` (`224×224`, `argmax`) | `92.74%` (`FN=18`) | `96.89%` (`FP=8`) | `7.26%` | `3.11%` | `94.81%` | `0.9928` |
| Baseline `EfficientNet-B0` (`224×224`, `P(DR)>=0.50`) | `93.55%` (`FN=16`) | `96.50%` (`FP=9`) | `6.45%` | `3.50%` | `95.02%` | `0.9928` |
| `phase9_bin_effb0_sqcrop_300` (`B0`, `300×300`, `square_crop`) | `98.79%` (`FN=3`) | `96.11%` (`FP=10`) | `1.21%` | `3.89%` | `97.45%` | `0.9979` |
| `phase9_bin_effb2_graham_300` (`B2`, `300×300`, `ben_graham`) | `97.58%` (`FN=6`) | `97.28%` (`FP=7`) | `2.42%` | `2.72%` | `97.43%` | `0.9969` |
| `phase9_bin_effb3_sqcrop_300` (`B3`, `300×300`, `square_crop`) | `97.58%` (`FN=6`) | `96.89%` (`FP=8`) | `2.42%` | `3.11%` | `97.23%` | `0.9967` |
| **`phase9_bin_effb2_sqcrop_300` (Selected Stage 1 @ `0.48`)** | **`97.98%` (`FN=5`)** | **`97.67%` (`FP=6`)** | **`2.02%`** | **`2.33%`** | **`97.82%`** | **`0.9975`** |
| **Two-Stage (`B2 Stage 1 + B2 5-Class Stage 2`)** | **Stage-1 above** | **Stage-1 above** | — | — | **5-Cls BalAcc `65.73%`** | **QWK `0.8831`** |

- **Three-Zone Safe Screening (`[0.25, 0.48]` locked on `val.csv`):** Routes borderline scores `[0.25, 0.48)`, inter-model disagreements, and `WARNING`-quality uploads to **`Uncertain – further professional evaluation required`** rather than clearing them as `No DR detected` (`1` missed DR out of `246` `No DR detected` outputs on held-out test, catching `4/5` borderline false negatives inside `Uncertain`).
- **Clinical Scope:** Research screening prototype only — not clinically validated for standalone medical diagnosis.

---

## 9. Bilateral Retinal Screening & Healthcare Dashboard

- **Independent Left (OS) & Right (OD) Analysis (`POST /api/predict-bilateral`):** Accepts optional `left_file`, optional `right_file`, and patient screening metadata (`patient_id`, `patient_name`, `age`, `gender`, `screening_date`, `notes`). Each eye undergoes independent image validation, quality assessment, DR prediction, Grad-CAM generation, temperature calibration, and reliability evaluation. If only one eye is provided, the fellow eye is explicitly reported as `Not Provided` (`status: "NOT_PROVIDED"`). If one eye fails validation while the fellow eye succeeds, the valid eye's complete analysis is preserved.
- **Preserved Single-Eye Endpoint:** `POST /api/predict` remains intact and backward-compatible.
- **Persistent Screening History & Live Dashboard (`GET /api/dashboard/summary`, `GET /api/screenings`, `GET /api/screenings/{screening_id}`):** Stores structured screening records in SQLite (`artifacts/screening_history.db`, configurable via `NETRARAKSHAK_HISTORY_DB`) with zero raw retinal images or base64 PNG overlays persisted to disk. Dashboard totals and recent screening lists reflect genuine database records (all zeroes when empty).
- **Bilateral PDF Export (`POST /api/report/bilateral-pdf`):** Generates a downloadable bilateral PDF screening report containing patient metadata, an OS vs OD side-by-side comparison table, independent eye cards (`Original` + `Grad-CAM Overlay`, 5-class probabilities, binary DR score, quality assessment, reliability), explicit `Not Provided` / `Analysis Failed` notices, and full research-prototype safety disclaimers.

---

## 10. Offline Screening & Synchronisation + Kannada/English Multilingual Support

### Offline-First PWA & IndexedDB Architecture
- **PWA Shell (`/manifest.webmanifest`, `/sw.js`, `/offline.html`):** Service Worker (`netrarakshak-static-v1`) caches only static UI shell assets, icons, JS modules, and i18n JSON dictionaries. `/api/*` calls, uploads, and patient data are **never** cached in Service Worker Cache Storage. IndexedDB stores remain preserved across SW updates.
- **Local IndexedDB Storage (`src/netrarakshak/web/static/js/offline_db.js`):**
  - Stores patient metadata, consent flag, camera metadata, local UUID (`local_screening_id`), idempotency keys, sync state (`DRAFT`, `SAVED_OFFLINE`, `PENDING_SYNC`, `SYNCING`, `PENDING_AI_ANALYSIS`, `AI_ANALYSIS_COMPLETED`, `PARTIALLY_COMPLETED`, `SYNC_FAILED`, `CONFLICT`, `FULLY_SYNCED`), retry counters, error details, and Left (`OS`) / Right (`OD`) images directly as binary **Blobs** (zero `localStorage` PII, zero unnecessary Base64).
  - Never simulates AI predictions offline; unanalyzed offline records clearly display `AI Analysis Pending — Connect to the server to complete screening`.
- **Client-Side Security, Encryption & Managed-Device Note:**
  - Optional browser **Web Crypto AES-GCM (256-bit via PBKDF2)** vault passphrase encrypts patient metadata and eye Blobs in IndexedDB before writing, keeping the derived `CryptoKey` strictly in memory (zero hardcoded client secrets).
  - **Managed-Device Limitation:** Browser IndexedDB on shared/unattended devices should only be used on clinic terminals protected by OS-level full-disk encryption, screen lock, and per-operator accounts. Configurable retention pruning (`retention_days`) deletes only `FULLY_SYNCED` local copies older than the retention window and never deletes pending or conflicted records.
- **Idempotent Sync Protocol (`src/netrarakshak/web/app.py`, `src/netrarakshak/web/history_store.py`):**
  - `POST /api/sync/screenings` — Idempotent record upsert (`local_screening_id`, `idempotency_key`, optimistic version/timestamp check returning HTTP `409 Conflict` rather than silently overwriting newer server records).
  - `POST /api/sync/screenings/{local_id}/eye` — Independent Left (`OS`) or Right (`OD`) Blob upload with `eye_idempotency_key` replay protection, server quality gate check, and full AI/Grad-CAM inference when model is loaded (handling partial failures without corrupting the fellow eye).
  - `POST /api/sync/screenings/{local_id}/finalize` & `GET /api/sync/status/{local_id}` — Finalizes `FULLY_SYNCED` / `PARTIALLY_COMPLETED` state and reports server version.

### Complete English & Kannada (`ಕನ್ನಡ`) Multilingual Support
- **Central i18n Framework (`src/netrarakshak/web/static/i18n/`):** Instant `EN | ಕನ್ನಡ` header language switcher updating navigation, dashboard cards, consent, Left (`OS` — `ಎಡ ಕಣ್ಣು`) / Right (`OD` — `ಬಲ ಕಣ್ಣು`) uploaders, Smart QA labels, offline sync states, and reports without page reload or state loss.
- **Bilingual ReportLab PDF Generation (`src/netrarakshak/web/pdf_report.py`, `src/netrarakshak/web/pdf_translations.py`):** Supports `language="en" | "kn"` on both `/api/report/bilateral-pdf` and `/api/report/pdf` using registered Unicode Kannada TrueType fonts (`Nirmala.ttc` / optional `static/fonts/NotoSansKannada-*.ttf`).

