(() => {
  const STORAGE_KEY = "netrarakshak_lang";
  const SUPPORTED = new Set(["en", "kn"]);
  const catalogs = { en: null, kn: null };
  const listeners = new Set();
  let activeLang = "en";

  const VALUE_TRANSLATIONS_KN = {
    // Technical QA Status & Badges
    "GOOD": "ಉತ್ತಮ",
    "Good": "ಉತ್ತಮ",
    "WARNING": "ಎಚ್ಚರಿಕೆ",
    "Warning": "ಎಚ್ಚರಿಕೆ",
    "UNSUITABLE": "ಸೂಕ್ತವಲ್ಲ",
    "Unsuitable": "ಸೂಕ್ತವಲ್ಲ",
    "NOT_PROVIDED": "ಒದಗಿಸಲಾಗಿಲ್ಲ",
    "Not Provided": "ಒದಗಿಸಲಾಗಿಲ್ಲ",
    "Unavailable": "ಲಭ್ಯವಿಲ್ಲ",
    "Failed / Unsuitable": "ವಿಫಲವಾಗಿದೆ / ಸೂಕ್ತವಲ್ಲ",
    "Analysis Failed": "ವಿಶ್ಲೇಷಣೆ ವಿಫಲವಾಗಿದೆ",
    "Image Unsuitable / Failed": "ಚಿತ್ರ ಸೂಕ್ತವಲ್ಲ / ವಿಫಲವಾಗಿದೆ",
    "Unspecified Camera": "ನಿರ್ದಿಷ್ಟಪಡಿಸದ ಕ್ಯಾಮೆರಾ",
    // QA Parameters & Status Labels
    "Blur / Focus": "ಮಸುಕು / ಫೋಕಸ್",
    "Focus / Blur": "ಮಸುಕು / ಫೋಕಸ್",
    "Brightness / Exposure": "ಪ್ರಕಾಶ / ಎಕ್ಸ್‌ಪೋಶರ್",
    "Brightness": "ಪ್ರಕಾಶ",
    "Contrast": "ಕಾಂಟ್ರಾಸ್ಟ್",
    "Field of View": "ದೃಷ್ಟಿ ಕ್ಷೇತ್ರ (FOV)",
    "Field of view": "ದೃಷ್ಟಿ ಕ್ಷೇತ್ರ (FOV)",
    "Image Validity": "ಚಿತ್ರದ ಮಾನ್ಯತೆ",
    "Image validity": "ಚಿತ್ರದ ಮಾನ್ಯತೆ",
    "Sharp": "ಸ್ಪಷ್ಟವಾಗಿದೆ",
    "Blurry": "ಮಸುಕಾಗಿದೆ",
    "Blur warning": "ಮಸುಕಿನ ಎಚ್ಚರಿಕೆ",
    "Acceptable": "ಸಮರ್ಪಕವಾಗಿದೆ",
    "Balanced": "ಸಮತೋಲಿತವಾಗಿದೆ",
    "Exposure warning": "ಪ್ರಕಾಶದ ಎಚ್ಚರಿಕೆ",
    "Underexposed": "ಕಡಿಮೆ ಪ್ರಕಾಶ",
    "Overexposed": "ಅತಿಯಾದ ಪ್ರಕಾಶ",
    "Uneven Illumination": "ಅಸಮಾನ ಬೆಳಕು",
    "Adequate": "ಸಮರ್ಪಕವಾಗಿದೆ",
    "Low contrast": "ಕಡಿಮೆ ಕಾಂಟ್ರಾಸ್ಟ್",
    "Low Contrast": "ಕಡಿಮೆ ಕಾಂಟ್ರಾಸ್ಟ್",
    "Restricted FOV": "ಸೀಮಿತ ದೃಷ್ಟಿ ಕ್ಷೇತ್ರ",
    "Restricted / Cropped": "ಸೀಮಿತ / ಕತ್ತರಿಸಿದ ಕ್ಷೇತ್ರ",
    "Valid": "ಮಾನ್ಯವಾಗಿದೆ",
    "Not Evaluated": "ಮೌಲ್ಯಮಾಪನ ಮಾಡಲಾಗಿಲ್ಲ",
    // DR Outcomes & Classifications (preserving clinical terms + Kannada meaning)
    "No DR": "No DR — ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆಗಳು ಪತ್ತೆಯಾಗಿಲ್ಲ",
    "Mild": "Mild NPDR — ಸೌಮ್ಯ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆ",
    "Mild NPDR": "Mild NPDR — ಸೌಮ್ಯ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆ",
    "Moderate": "Moderate NPDR — ಮಧ್ಯಮ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆ",
    "Moderate NPDR": "Moderate NPDR — ಮಧ್ಯಮ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆ",
    "Severe": "Severe NPDR — ತೀವ್ರ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆ",
    "Severe NPDR": "Severe NPDR — ತೀವ್ರ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಬದಲಾವಣೆ",
    "Proliferative DR": "Proliferative DR — ಹೊಸ ರಕ್ತನಾಳಗಳ ಬೆಳವಣಿಗೆಯೊಂದಿಗೆ ಕಾಣಿಸಿಕೊಳ್ಳುವ ತೀವ್ರ ಹಂತದ ಮಧುಮೇಹ ಸಂಬಂಧಿತ ರೆಟಿನಾ ಕಾಯಿಲೆ",
    "DR Detected": "DR ಪತ್ತೆಯಾಗಿದೆ",
    "DR detected": "DR ಪತ್ತೆಯಾಗಿದೆ",
    "No DR detected": "DR ಪತ್ತೆಯಾಗಿಲ್ಲ",
    "Uncertain": "ಅನಿಶ್ಚಿತ — ತಜ್ಞರ ಪರಿಶೀಲನೆ ಅಗತ್ಯ",
    "Uncertain – further professional evaluation required": "ಅನಿಶ್ಚಿತ — ನೇತ್ರತಜ್ಞರಿಂದ ಹೆಚ್ಚಿನ ಪರಿಶೀಲನೆ ಅಗತ್ಯವಿದೆ",
    // Confidence, Uncertainty & Reliability
    "Higher model confidence": "ಹೆಚ್ಚಿನ ಮಾದರಿ ವಿಶ್ವಾಸ",
    "Higher confidence": "ಹೆಚ್ಚಿನ ವಿಶ್ವಾಸ",
    "Moderate model confidence": "ಮಧ್ಯಮ ಮಾದರಿ ವಿಶ್ವಾಸ",
    "Moderate confidence": "ಮಧ್ಯಮ ವಿಶ್ವಾಸ",
    "Lower model confidence": "ಕಡಿಮೆ ಮಾದರಿ ವಿಶ್ವಾಸ",
    "Low confidence": "ಕಡಿಮೆ ವಿಶ್ವಾಸ",
    "High uncertainty": "ಹೆಚ್ಚಿನ ಅನಿಶ್ಚಿತತೆ",
    "Moderate uncertainty": "ಮಧ್ಯಮ ಅನಿಶ್ಚಿತತೆ",
    "Low uncertainty": "ಕಡಿಮೆ ಅನಿಶ್ಚಿತತೆ",
    "Prediction available": "ಫಲಿತಾಂಶ ಲಭ್ಯವಿದೆ",
    "Prediction available with caution": "ಎಚ್ಚರಿಕೆಯೊಂದಿಗೆ ಫಲಿತಾಂಶ ಲಭ್ಯವಿದೆ",
    "Insufficient prediction reliability": "ವಿಶ್ವಾಸಾರ್ಹತೆ ಸಾಕಷ್ಟಿಲ್ಲ — ಮರು-ಪರೀಕ್ಷೆ ಅಗತ್ಯ",
    "Reliable": "ವಿಶ್ವಾಸಾರ್ಹ",
    "Use with Caution": "ಎಚ್ಚರಿಕೆಯಿಂದ ಬಳಸಿ",
    "Caution": "ಎಚ್ಚರಿಕೆ",
    // Overall Bilateral Statuses
    "Review Required — DR Suspected": "ಪರಿಶೀಲನೆ ಅಗತ್ಯ — DR ಶಂಕೆ",
    "Awaiting Clinical Review — Uncertain / Caution": "ಕ್ಲಿನಿಕಲ್ ಪರಿಶೀಲನೆ ಬಾಕಿ — ಅನಿಶ್ಚಿತ / ಎಚ್ಚರಿಕೆ",
    "Incomplete Bilateral Screening (One Eye Not Provided)": "ಅಪೂರ್ಣ ದ್ವಿಪಕ್ಷೀಯ ತಪಾಸಣೆ (ಒಂದು ಕಣ್ಣು ಒದಗಿಸಲಾಗಿಲ್ಲ)",
    "Review Required — Partial Analysis (One Eye Failed)": "ಪರಿಶೀಲನೆ ಅಗತ್ಯ — ಭಾಗಶಃ ವಿಶ್ಲೇಷಣೆ (ಒಂದು ಕಣ್ಣು ವಿಫಲವಾಗಿದೆ)",
    "Review Required — Image Quality / Analysis Failed": "ಪರಿಶೀಲನೆ ಅಗತ್ಯ — ಚಿತ್ರದ ಗುಣಮಟ್ಟ / ವಿಶ್ಲೇಷಣೆ ವಿಫಲವಾಗಿದೆ",
    "Completed — No DR Detected (Screening Only)": "ಪೂರ್ಣಗೊಂಡಿದೆ — DR ಪತ್ತೆಯಾಗಿಲ್ಲ (ತಪಾಸಣೆ ಮಾತ್ರ)",
    "Completed": "ಪೂರ್ಣಗೊಂಡಿದೆ",
    "Human Assessment Required — Referred / Operator Reviewed": "ಮಾನವ ಮೌಲ್ಯಮಾಪನ ಅಗತ್ಯ — ತಜ್ಞರಿಗೆ ಶಿಫಾರಸು / ಆಪರೇಟರ್ ಪರಿಶೀಲನೆ",
    "Pending AI Analysis": "AI ವಿಶ್ಲೇಷಣೆ ಬಾಕಿಯಿದೆ",
    // Comparison Parameters
    "Image status": "ಚಿತ್ರದ ಸ್ಥಿತಿ",
    "Image Status": "ಚಿತ್ರದ ಸ್ಥಿತಿ",
    "Binary DR screening": "DR ತಪಾಸಣಾ ಫಲಿತಾಂಶ",
    "Binary DR Outcome": "DR ತಪಾಸಣಾ ಫಲಿತಾಂಶ",
    "Binary DR Score": "DR ಸಂಭವನೀಯತೆ ಅಂಕ",
    "Predicted grade": "ಅಂದಾಜು DR ಹಂತ",
    "Severity Grade": "ತೀವ್ರತಾ ಹಂತ",
    "DR probability": "DR ಸಂಭವನೀಯತೆ",
    "No-DR probability": "No DR ಸಂಭವನೀಯತೆ",
    "Confidence": "ವಿಶ್ವಾಸ",
    "Uncertainty": "ಅನಿಶ್ಚಿತತೆ",
    "Image quality": "ಚಿತ್ರದ ಗುಣಮಟ್ಟ",
    "Image Quality": "ಚಿತ್ರದ ಗುಣಮಟ್ಟ",
    "Reliability": "ವಿಶ್ವಾಸಾರ್ಹತೆ",
  };

  // Substring/regex pattern translators so dynamic backend reasons, QA alerts, and errors become natural Kannada
  const DYNAMIC_PATTERNS_KN = [
    [/^Analyzed \((\d+[×x]\d+ px)\)$/i, (_, d) => `ವಿಶ್ಲೇಷಿಸಲಾಗಿದೆ (${d})`],
    [/^([A-Z]+(?:\s*\/\s*[A-Za-z]+)?) · \(([0-9.]+)%\s*calibrated\)$/i, (m, st, pct) => `${VALUE_TRANSLATIONS_KN[st] || st} · (${pct}% ಕ್ಯಾಲಿಬ್ರೇಟೆಡ್)`],
    [/Low focus sharpness detected/i, () => "ಚಿತ್ರದ ಫೋಕಸ್ ಸ್ಪಷ್ಟತೆ ಕಡಿಮೆಯಿದೆ (ಮಸುಕಾಗಿದೆ)."],
    [/Image appears underexposed/i, () => "ಚಿತ್ರವು ತುಂಬಾ ಕತ್ತಲೆಯಾಗಿದೆ (ಕಡಿಮೆ ಪ್ರಕಾಶ)."],
    [/Image appears overexposed/i, () => "ಚಿತ್ರದಲ್ಲಿ ಬೆಳಕು ಅತಿಯಾಗಿದೆ (ಹೆಚ್ಚು ಪ್ರಕಾಶ)."],
    [/Uneven retinal illumination detected/i, () => "ರೆಟಿನಾದಲ್ಲಿ ಬೆಳಕು ಅಸಮಾನವಾಗಿ ಹಂಚಿಕೆಯಾಗಿದೆ."],
    [/Low image contrast/i, () => "ಚಿತ್ರದ ಕಾಂಟ್ರಾಸ್ಟ್ ಕಡಿಮೆಯಾಗಿದೆ."],
    [/Excessive dark background or missing retinal field/i, () => "ಕಪ್ಪು ಅಂಚು ಅತಿಯಾಗಿದೆ ಅಥವಾ ರೆಟಿನಾ ವೃತ್ತವು ಪೂರ್ಣವಾಗಿಲ್ಲ."],
    [/Low image resolution/i, () => "ಚಿತ್ರದ ರೆಸಲ್ಯೂಶನ್ ಕಡಿಮೆಯಿದೆ."],
    [/All technical image-quality heuristics passed/i, () => "ತಾಂತ್ರಿಕ ಚಿತ್ರ-ಗುಣಮಟ್ಟದ ಎಲ್ಲಾ ಪರಿಶೀಲನೆಗಳು ಉತ್ತಮವಾಗಿವೆ."],
    [/Uploaded image failed technical validity checks/i, () => "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಚಿತ್ರವು ತಾಂತ್ರಿಕ ಮಾನ್ಯತೆ ಪರೀಕ್ಷೆಯಲ್ಲಿ ವಿಫಲವಾಗಿದೆ."],
    [/Refocus the fundus camera/i, () => "ರೆಟಿನಾ ರಕ್ತನಾಳಗಳು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣುವಂತೆ ಕ್ಯಾಮೆರಾ ಫೋಕಸ್ ಸರಿಪಡಿಸಿ ಮತ್ತು ಸಾಧನವನ್ನು ಸ್ಥಿರವಾಗಿ ಹಿಡಿಯಿರಿ."],
    [/Increase flash or illumination slightly/i, () => "ಕ್ಯಾಮೆರಾ ಬೆಳಕು (Illumination) ಸ್ವಲ್ಪ ಹೆಚ್ಚಿಸಿ ಮತ್ತು ರೋಗಿಯ ಕಣ್ಣು ಸರಿಯಾಗಿ ತೆರೆದಿರುವುದನ್ನು ಖಚಿತಪಡಿಸಿ."],
    [/Reduce flash intensity/i, () => "ಅತಿಯಾದ ಬೆಳಕಿನ ಪ್ರತಿಫಲನವನ್ನು ತಪ್ಪಿಸಲು ಫ್ಲ್ಯಾಶ್ ತೀವ್ರತೆಯನ್ನು ಕಡಿಮೆ ಮಾಡಿ."],
    [/Center the retinal fundus/i, () => "ರೆಟಿನಾ ವೃತ್ತವು ಚೌಕಟ್ಟಿನ ಮಧ್ಯಭಾಗದಲ್ಲಿ ಸಂಪೂರ್ಣವಾಗಿ ಕಾಣುವಂತೆ ಮರು-ಹೊಂದಿಸಿ."],
    [/Clean the optical lens/i, () => "ಕ್ಯಾಮೆರಾ ಲೆನ್ಸ್ ಸ್ವಚ್ಛಗೊಳಿಸಿ ಮತ್ತು ಕೋಣೆಯ ಬೆಳಕನ್ನು ನಿಯಂತ್ರಿಸಿ."],
    [/Capture at higher resolution/i, () => "ಉತ್ತಮ ವಿವರಗಳಿಗಾಗಿ ಕನಿಷ್ಠ 224×224 ಪಿಕ್ಸೆಲ್ ಅಥವಾ ಹೆಚ್ಚಿನ ರೆಸಲ್ಯೂಶನ್‌ನಲ್ಲಿ ಚಿತ್ರ ತೆಗೆಯಿರಿ."],
    [/Dedicated binary DR detector score \(([^)]+)\) exceeded/i, (_, s) => `DR ಪತ್ತೆ ಅಂಕ (${s}) ಸುರಕ್ಷತಾ ಮಿತಿಯನ್ನು ಮೀರಿದೆ; ತಜ್ಞ ನೇತ್ರಪರೀಕ್ಷೆ ಶಿಫಾರಸು ಮಾಡಲಾಗಿದೆ.`],
    [/Retinal image quality had clinically limiting artifacts/i, () => "ಚಿತ್ರದ ಗುಣಮಟ್ಟದ ಮಿತಿಗಳಿಂದಾಗಿ ಇದನ್ನು ಸುರಕ್ಷಿತವಾಗಿ No DR ಎಂದು ಘೋಷಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ."],
    [/Mild technical QA advisory noted/i, () => "ಸೌಮ್ಯ ತಾಂತ್ರಿಕ ಗುಣಮಟ್ಟದ ಎಚ್ಚರಿಕೆ ಗಮನಿಸಲಾಗಿದೆ (ಪ್ರಮುಖ ರೆಟಿನಾ ವಿವರಗಳು ಗೋಚರಿಸುತ್ತವೆ)."],
    [/Image quality passed automated checks/i, () => "ಚಿತ್ರದ ಗುಣಮಟ್ಟ, ಮಾದರಿ ವಿಶ್ವಾಸ ಮತ್ತು Grad-CAM ವಿಶ್ಲೇಷಣೆ ಸಮರ್ಪಕವಾಗಿ ಪೂರ್ಣಗೊಂಡಿವೆ."],
    [/Schedule a comprehensive dilated fundus examination/i, () => "ಇದು AI ತಪಾಸಣಾ ಸಹಾಯಕ ಮಾತ್ರ. ದಯವಿಟ್ಟು ಅರ್ಹ ನೇತ್ರತಜ್ಞರಿಂದ ಸಮಗ್ರ ಕಣ್ಣಿನ ಪರೀಕ್ಷೆ ಮಾಡಿಸಿ."],
    [/Refer to a qualified ophthalmologist/i, () => "ಸಮಗ್ರ ರೆಟಿನಾ ಪರೀಕ್ಷೆಗಾಗಿ ಅರ್ಹ ನೇತ್ರತಜ್ಞರಿಗೆ ಶಿಫಾರಸು ಮಾಡಿ."],
    [/Research screening result available/i, () => "ಸಂಶೋಧನಾ ತಪಾಸಣಾ ಫಲಿತಾಂಶ ಲಭ್ಯವಿದೆ; ದಯವಿಟ್ಟು ನೇತ್ರತಜ್ಞರಿಂದ ದೃಢಪಡಿಸಿ."],
    [/Trained model is not loaded/i, () => "AI ಮಾದರಿ ಲೋಡ್ ಆಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಮಾಡೆಲ್ ಫೈಲ್ ಮತ್ತು ಮ್ಯಾನಿಫೆಸ್ಟ್ ಪರಿಶೀಲಿಸಿ."],
    [/Invalid image file signature/i, () => "ಅಮಾನ್ಯ ಚಿತ್ರ ಫೈಲ್. ದಯವಿಟ್ಟು ಮಾನ್ಯ JPG ಅಥವಾ PNG ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."],
    [/Unsupported file extension/i, () => "ಬೆಂಬಲಿಸದ ಫೈಲ್ ಪ್ರಕಾರ. ದಯವಿಟ್ಟು JPG, JPEG ಅಥವಾ PNG ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."],
    [/exceeds.*15 MB/i, () => "ಚಿತ್ರದ ಗಾತ್ರವು ಗರಿಷ್ಠ 15 MB ಮಿತಿಯನ್ನು ಮೀರಿದೆ."],
  ];

  function resolvePath(obj, keyPath) {
    if (!obj || !keyPath) return undefined;
    return String(keyPath)
      .split(".")
      .reduce((acc, part) => (acc && Object.prototype.hasOwnProperty.call(acc, part) ? acc[part] : undefined), obj);
  }

  function interpolate(str, params) {
    if (!params || typeof str !== "string") return str;
    return str.replace(/\{(\w+)\}/g, (_, k) => (params[k] !== undefined && params[k] !== null ? String(params[k]) : ""));
  }

  function t(key, params = null) {
    const val = resolvePath(catalogs[activeLang], key) ?? resolvePath(catalogs.en, key) ?? key;
    return typeof val === "string" ? interpolate(val, params) : key;
  }

  function translateValue(val) {
    const text = String(val ?? "").trim();
    if (!text || activeLang !== "kn") return String(val ?? "");
    if (Object.prototype.hasOwnProperty.call(VALUE_TRANSLATIONS_KN, text)) {
      return VALUE_TRANSLATIONS_KN[text];
    }
    for (const [rx, fn] of DYNAMIC_PATTERNS_KN) {
      const m = text.match(rx);
      if (m) return fn(...m);
    }
    return String(val ?? "");
  }

  function applyDomTranslations(root = document) {
    document.documentElement.lang = activeLang === "kn" ? "kn" : "en";
    document.body.classList.toggle("lang-kn", activeLang === "kn");

    root.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      const txt = t(key);
      if (txt && txt !== key) el.textContent = txt;
    });
    root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      const txt = t(key);
      if (txt && txt !== key) el.setAttribute("placeholder", txt);
    });
    root.querySelectorAll("[data-i18n-aria]").forEach((el) => {
      const key = el.getAttribute("data-i18n-aria");
      const txt = t(key);
      if (txt && txt !== key) el.setAttribute("aria-label", txt);
    });
    root.querySelectorAll("[data-i18n-title]").forEach((el) => {
      const key = el.getAttribute("data-i18n-title");
      const txt = t(key);
      if (txt && txt !== key) el.setAttribute("title", txt);
    });

    document.querySelectorAll("[data-lang-switch]").forEach((btn) => {
      const isCur = btn.getAttribute("data-lang-switch") === activeLang;
      btn.classList.toggle("active", isCur);
      btn.setAttribute("aria-pressed", isCur ? "true" : "false");
    });
  }

  async function loadLocale(lang) {
    if (catalogs[lang]) return catalogs[lang];
    const res = await fetch(`/static/i18n/locales/${lang}.json`, { cache: "no-cache" });
    if (!res.ok) throw new Error(`Failed to load locale ${lang}`);
    catalogs[lang] = await res.json();
    return catalogs[lang];
  }

  async function setLanguage(lang) {
    const norm = SUPPORTED.has(lang) ? lang : "en";
    try {
      await loadLocale("en");
      if (norm !== "en") await loadLocale(norm);
    } catch (_) {}
    activeLang = norm;
    try {
      localStorage.setItem(STORAGE_KEY, norm);
    } catch (_) {}
    applyDomTranslations();
    listeners.forEach((cb) => {
      try {
        cb(norm);
      } catch (_) {}
    });
    window.dispatchEvent(new CustomEvent("netrarakshak:langchange", { detail: { lang: norm } }));
  }

  function getLanguage() {
    return activeLang;
  }

  function onLanguageChange(cb) {
    if (typeof cb === "function") listeners.add(cb);
    return () => listeners.delete(cb);
  }

  async function initI18n() {
    let saved = "en";
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw && SUPPORTED.has(raw)) saved = raw;
    } catch (_) {}
    await Promise.all([loadLocale("en").catch(() => {}), loadLocale("kn").catch(() => {})]);
    activeLang = SUPPORTED.has(saved) ? saved : "en";
    applyDomTranslations();
    document.querySelectorAll("[data-lang-switch]").forEach((btn) => {
      btn.addEventListener("click", () => setLanguage(btn.getAttribute("data-lang-switch")));
    });
    return activeLang;
  }

  window.NRI18n = {
    t,
    translateValue,
    getLanguage,
    setLanguage,
    initI18n,
    applyDomTranslations,
    onLanguageChange,
  };
})();
