# NetraRakshak AI — Complete Kannada Localization & PDF Rendering Audit (Phase 1)

Inspected source files:
- `src/netrarakshak/web/static/index.html`
- `src/netrarakshak/web/static/app.js`
- `src/netrarakshak/web/static/i18n/index.js`, `en.json`, `kn.json`
- `src/netrarakshak/web/static/js/sync_manager.js`, `offline_db.js`
- `src/netrarakshak/web/pdf_report.py`, `pdf_translations.py`
- `src/netrarakshak/web/inference_service.py`, `quality_assessment.py`, `reliability.py`

## 1. Root Cause 1 — Mixed Kannada & English Interface (`app.js` / `kn.json`)
While `index.html` static tags use `data-i18n`, dynamically rendered JavaScript sections in `app.js` still emit hardcoded English sentences, buttons, and mixed strings in Kannada mode:
1. **Header / Connectivity:** `Online · AI Ready` mixed string; offline banner sub-badges.
2. **Dashboard:**
   - Recent screenings empty message (`No screenings recorded yet. Click '+ New Screening' above to start.`) & `View` button.
   - Camera tracking empty state (`No camera capture records recorded yet.`) and camera labels (`Unspecified Camera`).
3. **New Screening & Smart Image-Quality Assistant (`renderQaAssistantPanel`, `renderBilateralQaComparison`, `updateSubmitState`, `openConfirmationModal`):**
   - `Human Assessment Required`, `Blocked — Recapture Required`, `Warning — Allowed`, `Quality Good`, `Allowed with Caution`, `Ready`, `Attempt X / 2`, `Unsuitable Attempt X / 2`, `Practical Recapture Instructions:`.
   - Submit summary lines (`Both Eyes Ready...`, `Left Eye (OS) Ready...`, `Run Left Eye (OS) Only`, `All uploaded images passed technical quality checks...`, `Caution: technical image-quality warning(s) detected...`).
   - Entire Pre-Analysis Confirmation Modal (`Record ID: ... · Screening Date: ...`, `Not Provided (excluded)`, `Unsuitable — Blocked (retake required)`, `Technical Image-Quality Caution`, `Research Prototype Notice`).
   - Dynamic backend QA strings (`summary_note`, `detected_issues`, `recommendations`, `assistant.parameters`, `assistant.explanations`, `assistant.retake_suggestions`) displayed verbatim in English.
4. **AI Screening Results (`renderEyeResultCard`, `renderBilateralResults`, `patientTimelineCard`, `reportsActivePreview`):**
   - `BINARY DR SCREENING & SEVERITY SUMMARY`, `Predicted Grade: ...`, `Runtime: ... · Model: ...`, `AI-generated research screening result — not a confirmed diagnosis.`, `Combined DR Score`, `Stage-1 binary B2 score & 5-class DR mass`, `No-DR Probability (Class 0)`, `Five-Class No DR softmax share`, `Five-Class Probabilities`, `Calibrated T=...`, `Uncalibrated softmax`.
   - `Grad-CAM Visual Explainability`, `Grad-CAM Ready`, `Grad-CAM Limited`, `Grad-CAM Overlay`, `Heatmap`, `Original`, `Side-by-Side`, `⤢ Fullscreen`, `Confidence, Reliability & Image Quality`, `Quality Parameter`, `Status`, `Detail`, `Image Quality Problems Detected`, `Suggested Retake Actions`.
   - `Current Visit`, `Open Visit`, `Active session ready: ...`, `Ref: ...`.
5. **Screening History & Reports (`populateHistoryRows`, operator review):**
   - `No screening records match the current view.`, `View`, `PDF`, `OS: GOOD`, `OD: NOT_PROVIDED`.
   - Operator outcome `<select>` options (`Human Assessment Required — Referred to Ophthalmologist`, etc.) and status text (`Recording operator assessment…`, `Recorded (...): Saved in History.`).
   - Unmapped API errors (`detail`) and dynamic `dr.reasons`, `rel.reasons`, `rel.recommended_action`.

## 2. Root Cause 2 — Unnatural / Transliterated Kannada Terminology in `kn.json`
Several existing keys in `kn.json` used awkward English transliterations or mixed English labels instead of natural, idiomatic clinical Kannada:
- `ಡ್ಯಾಶ್‌ಬೋರ್ಡ್` -> should be **`ಮುಖ್ಯಪುಟ`**
- `ಹೊಸ ಸ್ಕ್ರೀನಿಂಗ್` / `ಸ್ಕ್ರೀನಿಂಗ್ ಇತಿಹಾಸ` -> should be **`ಹೊಸ ತಪಾಸಣೆ`** / **`ತಪಾಸಣೆ ಇತಿಹಾಸ`**
- `ಆಫ್‌ಲೈನ್ ಮೋಡ್` -> should be **`ಆಫ್‌ಲೈನ್ ಸ್ಥಿತಿ`**
- `ಸಿಂಕ್ ಆಗುತ್ತಿದೆ` -> should be **`ಸಿಂಕ್ರೊನೈಸೇಶನ್ ಪ್ರಗತಿಯಲ್ಲಿದೆ`**
- `DR` severity classes & outcomes needed medically clear Kannada explanations paired with standard international abbreviations (`DR`, `NPDR`, `OS`, `OD`, `AI`, `PDF`, `Grad-CAM`).
- Buttons and action links (`View`, `PDF`, `Retry`, `Save Offline`, `Upload`, `Replace`, `Remove`, `Cancel`, `Loading`) must be fully translated cleanly without breaking layout.

## 3. Root Cause 3 — Broken Kannada PDF Rendering (`pdf_report.py` & `pdf_translations.py`)
Investigation of `src/netrarakshak/web/pdf_report.py` revealed **three critical defects**:
1. **No OpenType Indic Text Shaping in ReportLab:** `uharfbuzz` / `rlPyCairo` were not available to ReportLab (`ReportLab 5.1.2`), so ReportLab wrote Kannada codepoints unshaped (glyph-by-glyph), breaking conjunct ligatures (`ಸ್ಕ್ರೀನಿಂಗ್`, `ತಪಾಸಣೆ`, `ವಿಶ್ವಾಸಾರ್ಹತೆ`, `ಮಧುಮೇಹ`) and misordering vowel signs (`ಿ`, `ೀ`, `ೆ`, `ೈ`).
2. **System Font Dependency:** `pdf_report.py` relied on `C:\Windows\Fonts\Nirmala.ttc`, not a bundled project `Noto Sans Kannada` TTF asset, risking missing glyphs across environments.
3. **Unlocalized Payload Strings in PDF:** Dynamic sentences (`dr.reasons`, `reliability.reasons`, `qa.detected_issues`, `qa.recommendations`, `operator_review`, `Model Checkpoint / Size`, `Execution Device`, `Class X — ...`, `Entropy=...`, `5-cls P(1..4)`, `Laplacian var=...`) were interpolated in English inside Kannada PDFs!

## 4. Recommended Solution Plan
1. Bundle legitimate **`NotoSansKannada-Regular.ttf`** and **`NotoSansKannada-Bold.ttf`** in `assets/fonts/` and copy to `src/netrarakshak/web/static/fonts/` (cached by Service Worker for offline web + PDF use).
2. Replace Kannada PDF rendering engine (or upgrade PDF generator using **`fpdf2` + `uharfbuzz`** OpenType shaping with embedded `NotoSansKannada-Regular.ttf` / `Bold.ttf` and verified `ToUnicode` glyph mapping) so BOTH visual rendering of Kannada conjuncts/matras AND extracted Unicode text in PDF viewers (`PyMuPDF`, `pypdf`, Chrome/Edge) are 100% accurate and readable.
3. Expand `en.json` and `kn.json` + presentation-layer pattern translators (`i18n/index.js` + `pdf_translations.py`) so every label, dynamic quality issue, retake action, reliability reason, DR score card, Grad-CAM caption, timeline, confirmation dialog, toast/error message, and PDF section translates cleanly and naturally between English and Kannada without page reload or data loss.
