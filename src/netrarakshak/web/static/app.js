(() => {
  const MAX_BYTES = 15 * 1024 * 1024;
  const GRADE_COLORS = ["#0d9488", "#2563eb", "#d97706", "#ea580c", "#b91c1c"];
  const t = (key, params = null) => (window.NRI18n ? window.NRI18n.t(key, params) : key);
  const tVal = (val) => (window.NRI18n ? window.NRI18n.translateValue(val) : String(val ?? ""));
  function getGradeNames() {
    return [
      t("grades.0") !== "grades.0" ? t("grades.0") : "0: No DR",
      t("grades.1") !== "grades.1" ? t("grades.1") : "1: Mild NPDR",
      t("grades.2") !== "grades.2" ? t("grades.2") : "2: Moderate NPDR",
      t("grades.3") !== "grades.3" ? t("grades.3") : "3: Severe NPDR",
      t("grades.4") !== "grades.4" ? t("grades.4") : "4: Proliferative DR",
    ];
  }

  // Layout & Navigation
  const sidebar = document.getElementById("app-sidebar");
  const sidebarOpenBtn = document.getElementById("sidebar-open-btn");
  const sidebarCloseBtn = document.getElementById("sidebar-close-btn");
  const topbarTitle = document.getElementById("topbar-title");
  let currentViewName = "dashboard";

  // Connectivity, Sync & PWA Controls
  const connectivityPill = document.getElementById("connectivity-status-pill");
  const connectivityText = document.getElementById("connectivity-status-text");
  const connectivityRetryBtn = document.getElementById("connectivity-retry-btn");
  const offlineGlobalBanner = document.getElementById("offline-global-banner");
  const pwaInstallBtn = document.getElementById("pwa-install-btn");
  const dashSyncNowBtn = document.getElementById("dash-sync-now-btn");
  const historySyncNowBtn = document.getElementById("history-sync-now-btn");
  const offlineHistoryTbody = document.getElementById("offline-history-tbody");
  const retentionDaysInput = document.getElementById("retention-days-input");
  const pruneSyncedBtn = document.getElementById("prune-synced-btn");
  const vaultStatusBadge = document.getElementById("vault-status-badge");
  const vaultPassphraseInput = document.getElementById("vault-passphrase-input");
  const vaultUnlockBtn = document.getElementById("vault-unlock-btn");
  const vaultDisableBtn = document.getElementById("vault-disable-btn");
  const reportLanguageSelect = document.getElementById("report-language-select");

  const views = {
    dashboard: document.getElementById("view-dashboard"),
    screening: document.getElementById("view-screening"),
    history: document.getElementById("view-history"),
    reports: document.getElementById("view-reports"),
  };

  // Patient Form Inputs
  const patientIdInput = document.getElementById("patient-id-input");
  const patientNameInput = document.getElementById("patient-name-input");
  const patientAgeInput = document.getElementById("patient-age-input");
  const patientGenderInput = document.getElementById("patient-gender-input");
  const screeningDateInput = document.getElementById("screening-date-input");
  const cameraModelInput = document.getElementById("camera-model-input");
  const patientNotesInput = document.getElementById("patient-notes-input");
  const patientConsentInput = document.getElementById("patient-consent-input");
  if (screeningDateInput && !screeningDateInput.value) {
    screeningDateInput.value = new Date().toISOString().slice(0, 10);
  }

  // Bilateral Upload & Action Elements
  const screeningError = document.getElementById("screening-error");
  const offlineDraftNotice = document.getElementById("offline-draft-notice");
  const uploadModeSummary = document.getElementById("upload-mode-summary");
  const uploadQaSubnote = document.getElementById("upload-qa-subnote");
  const saveOfflineBtn = document.getElementById("save-offline-btn");
  const predictBtn = document.getElementById("predict-btn");
  const predictBtnLabel = document.getElementById("predict-btn-label");
  const predictSpinner = document.getElementById("predict-spinner");
  const resetAllBtn = document.getElementById("reset-all-btn");
  const bilateralQaSummaryCard = document.getElementById("bilateral-qa-summary-card");
  const bilateralQaCompTbody = document.getElementById("bilateral-qa-comp-tbody");

  // Modals (Confirmation + Lightbox)
  const confirmModal = document.getElementById("confirm-screening-modal");
  const confirmModalBody = document.getElementById("confirm-modal-body");
  const confirmModalProceed = document.getElementById("confirm-modal-proceed");
  const confirmModalCancel = document.getElementById("confirm-modal-cancel");
  const confirmModalClose = document.getElementById("confirm-modal-close");

  const lightboxModal = document.getElementById("image-lightbox-modal");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxSubtitle = document.getElementById("lightbox-subtitle");
  const lightboxImg = document.getElementById("lightbox-image");
  const lightboxZoomLabel = document.getElementById("lightbox-zoom-label");
  const lightboxZoomIn = document.getElementById("lightbox-zoom-in");
  const lightboxZoomOut = document.getElementById("lightbox-zoom-out");
  const lightboxZoomReset = document.getElementById("lightbox-zoom-reset");
  const lightboxClose = document.getElementById("lightbox-close");

  // Bilateral Results Elements
  const bilateralResults = document.getElementById("bilateral-results");
  const resOverallBadge = document.getElementById("res-overall-badge");
  const resPatientMeta = document.getElementById("res-patient-meta");
  const resScreeningRef = document.getElementById("res-screening-ref");
  const comparisonTbody = document.getElementById("bilateral-comparison-tbody");
  const leftResultMount = document.getElementById("left-eye-result-mount");
  const rightResultMount = document.getElementById("right-eye-result-mount");
  const patientTimelineCard = document.getElementById("patient-timeline-card");
  const patientTimelineList = document.getElementById("patient-timeline-list");
  const downloadPdfBtn = document.getElementById("download-pdf-btn");
  const uploadAnotherBtn = document.getElementById("upload-another-btn");

  // History & Reports Elements
  const historySearchInput = document.getElementById("history-search-input");
  const historyDateFrom = document.getElementById("history-date-from");
  const historyDateTo = document.getElementById("history-date-to");
  const historyStatusFilter = document.getElementById("history-status-filter");
  const historyLeftFilter = document.getElementById("history-left-filter");
  const historyRightFilter = document.getElementById("history-right-filter");
  const historyFilterClear = document.getElementById("history-filter-clear");
  const historyRefreshBtn = document.getElementById("history-refresh-btn");
  const historyTableBody = document.getElementById("history-table-tbody");
  const reportsTableBody = document.getElementById("reports-table-tbody");
  const reportsActiveStatus = document.getElementById("reports-active-status");
  const reportsActivePreview = document.getElementById("reports-active-preview");
  const reportsExportActiveBtn = document.getElementById("reports-export-active-btn");

  // Operator Review Elements
  const operatorReviewCard = document.getElementById("operator-review-card");
  const operatorIdInput = document.getElementById("operator-id-input");
  const operatorOutcomeSelect = document.getElementById("operator-outcome-select");
  const operatorNotesInput = document.getElementById("operator-notes-input");
  const operatorReviewSubmitBtn = document.getElementById("operator-review-submit-btn");
  const operatorReviewStatus = document.getElementById("operator-review-status");

  const eyeState = {
    left: { file: null, objectUrl: null, qa: null, qaChecking: false, zoom: 1, rotation: 0, unsuitableAttempts: 0, retryLocked: false },
    right: { file: null, objectUrl: null, qa: null, qaChecking: false, zoom: 1, rotation: 0, unsuitableAttempts: 0, retryLocked: false },
  };
  let currentBilateral = null;
  let activeOfflineDraftId = null;
  let lightboxState = { zoom: 1, rotation: 0 };

  function closeSidebarMobile() {
    if (sidebar) sidebar.classList.remove("open");
  }
  if (sidebarOpenBtn) {
    sidebarOpenBtn.addEventListener("click", () => sidebar && sidebar.classList.add("open"));
  }
  if (sidebarCloseBtn) {
    sidebarCloseBtn.addEventListener("click", closeSidebarMobile);
  }

  function switchView(target) {
    if (!views[target]) return;
    currentViewName = target;
    Object.entries(views).forEach(([key, el]) => {
      const active = key === target;
      el.hidden = !active;
      el.classList.toggle("active", active);
    });
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      const isActive = btn.dataset.nav === target;
      btn.classList.toggle("active", isActive);
      if (isActive) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    if (topbarTitle) {
      const titleKey = `app.viewTitle.${target}`;
      const localized = t(titleKey);
      topbarTitle.textContent = localized !== titleKey ? localized : "NetraRakshak AI";
    }
    closeSidebarMobile();
    window.scrollTo({ top: 0, behavior: "smooth" });

    if (target === "dashboard") loadDashboard();
    if (target === "history" || target === "reports") loadHistoryAndReports();
  }

  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.preventDefault();
      switchView(btn.dataset.nav);
    });
  });

  function showError(msg) {
    screeningError.textContent = msg;
    screeningError.hidden = false;
  }

  function clearError() {
    screeningError.textContent = "";
    screeningError.hidden = true;
  }

  function badgeClassForText(text) {
    const t = String(text || "").toLowerCase();
    if (t.includes("no dr detected") || t === "good" || t === "valid" || t.includes("completed") || t === "ready") return "qa-good";
    if (t.includes("dr detected") || t.includes("dr suspected") || t.includes("unsuitable") || t.includes("failed") || t.includes("insufficient") || t.includes("blocked")) {
      return "qa-unsuitable";
    }
    if (t.includes("not provided") || t.includes("not evaluated") || t.includes("not uploaded")) return "qa-neutral";
    return "qa-warning";
  }

  function applyLightboxTransform() {
    if (!lightboxImg) return;
    lightboxImg.style.transform = `scale(${lightboxState.zoom}) rotate(${lightboxState.rotation}deg)`;
    if (lightboxZoomLabel) lightboxZoomLabel.textContent = `${Math.round(lightboxState.zoom * 100)}%`;
  }

  function openLightbox(src, title, subtitle, rotation = 0) {
    if (!lightboxModal || !lightboxImg || !src) return;
    lightboxState = { zoom: 1, rotation: rotation || 0 };
    lightboxImg.src = src;
    if (lightboxTitle) lightboxTitle.textContent = title || "Retinal Image Viewer";
    if (lightboxSubtitle) lightboxSubtitle.textContent = subtitle || "";
    applyLightboxTransform();
    lightboxModal.hidden = false;
  }

  function closeLightbox() {
    if (!lightboxModal) return;
    lightboxModal.hidden = true;
    if (lightboxImg) lightboxImg.removeAttribute("src");
  }

  if (lightboxZoomIn) {
    lightboxZoomIn.addEventListener("click", () => {
      lightboxState.zoom = Math.min(3, Number((lightboxState.zoom + 0.25).toFixed(2)));
      applyLightboxTransform();
    });
  }
  if (lightboxZoomOut) {
    lightboxZoomOut.addEventListener("click", () => {
      lightboxState.zoom = Math.max(0.5, Number((lightboxState.zoom - 0.25).toFixed(2)));
      applyLightboxTransform();
    });
  }
  if (lightboxZoomReset) {
    lightboxZoomReset.addEventListener("click", () => {
      lightboxState.zoom = 1;
      applyLightboxTransform();
    });
  }
  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightboxModal) {
    lightboxModal.addEventListener("click", (ev) => {
      if (ev.target === lightboxModal) closeLightbox();
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (lightboxModal && !lightboxModal.hidden) closeLightbox();
      if (confirmModal && !confirmModal.hidden) confirmModal.hidden = true;
    }
  });

  function isEyeReady(side) {
    const st = eyeState[side];
    if (!st.file || st.qaChecking) return false;
    if (st.qa && st.qa.status === "UNSUITABLE") return false;
    return true;
  }

  function isEyeServerAnalyzable(side) {
    const st = eyeState[side];
    if (!isEyeReady(side)) return false;
    if (st.qa && st.qa.offline_pending) return false;
    return true;
  }

  function renderBilateralQaComparison() {
    if (!bilateralQaSummaryCard || !bilateralQaCompTbody) return;
    const anyFile = Boolean(eyeState.left.file || eyeState.right.file);
    bilateralQaSummaryCard.hidden = !anyFile;
    if (!anyFile) return;

    bilateralQaCompTbody.innerHTML = "";
    const specs = [
      [t("table.leftEye"), eyeState.left],
      [t("table.rightEye"), eyeState.right],
    ];
    specs.forEach(([label, st]) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeElem("td", null, label));

      const tdQa = document.createElement("td");
      const tdWarn = document.createElement("td");
      const tdReady = document.createElement("td");

      if (!st.file) {
        tdQa.appendChild(makeElem("span", "qa-badge qa-neutral", tVal("Not Provided")));
        tdWarn.textContent = t("screening.qaNoImage");
        tdReady.appendChild(makeElem("span", "qa-badge qa-neutral", tVal("Not Provided")));
      } else if (st.qaChecking || !st.qa) {
        tdQa.appendChild(makeElem("span", "chip", t("screening.qaStatusAssessing")));
        tdWarn.textContent = t("screening.qaRunningChecks");
        tdReady.appendChild(makeElem("span", "chip", t("screening.checkingQuality")));
      } else if (st.qa.offline_pending) {
        tdQa.appendChild(makeElem("span", "qa-badge qa-warning", t("screening.qaOfflineBadge")));
        tdWarn.textContent = t("screening.qaOfflinePending");
        tdReady.appendChild(makeElem("span", "qa-badge qa-warning", tVal("Pending AI Analysis")));
      } else {
        const qaStatus = st.qa.status || "GOOD";
        const asst = st.qa.assistant || {};
        const issues = asst.explanations && asst.explanations.length ? asst.explanations : (st.qa.detected_issues || []);
        tdQa.appendChild(makeElem("span", `qa-badge ${badgeClassForText(qaStatus)}`, tVal(qaStatus)));
        tdWarn.textContent = issues.length ? issues.map((x) => tVal(x)).join(" ") : t("screening.qaNoneDetected");
        if (qaStatus === "UNSUITABLE") {
          tdReady.appendChild(makeElem("span", "qa-badge qa-unsuitable", t("screening.qaStatusBlocked")));
        } else if (qaStatus === "WARNING") {
          tdReady.appendChild(makeElem("span", "qa-badge qa-warning", t("screening.qaStatusAllowedCaution")));
        } else {
          tdReady.appendChild(makeElem("span", "qa-badge qa-good", t("screening.qaStatusReady")));
        }
      }
      tr.appendChild(tdQa);
      tr.appendChild(tdWarn);
      tr.appendChild(tdReady);
      bilateralQaCompTbody.appendChild(tr);
    });
  }

  function updateSubmitState() {
    const syncMgrState = window.NRSyncManager ? window.NRSyncManager.getState() : { reachable: navigator.onLine !== false, localEngineAvailable: false };
    const canInfer = Boolean(syncMgrState.reachable || syncMgrState.localEngineAvailable);
    const leftReady = isEyeReady("left");
    const rightReady = isEyeReady("right");
    const leftServerReady = isEyeServerAnalyzable("left");
    const rightServerReady = isEyeServerAnalyzable("right");
    const leftHas = Boolean(eyeState.left.file);
    const rightHas = Boolean(eyeState.right.file);
    const checking = eyeState.left.qaChecking || eyeState.right.qaChecking;

    if (saveOfflineBtn) {
      saveOfflineBtn.disabled = checking || !(leftHas || rightHas);
    }
    predictBtn.disabled = checking || !canInfer || !(leftServerReady || rightServerReady);
    renderBilateralQaComparison();

    if (checking) {
      uploadModeSummary.textContent = t("screening.checkingQuality");
      predictBtnLabel.textContent = t("screening.checkingQuality");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.checkingQualityWait");
      return;
    }

    if (!reachable && (leftReady || rightReady)) {
      uploadModeSummary.textContent = t("connectivity.offline");
      predictBtnLabel.textContent = t("screening.runBtnLabel");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.offlineSaveReady");
      return;
    }

    if (leftReady && rightReady) {
      const hasWarn = (eyeState.left.qa && eyeState.left.qa.status === "WARNING") || (eyeState.right.qa && eyeState.right.qa.status === "WARNING");
      uploadModeSummary.textContent = t("screening.submitBothReady");
      predictBtnLabel.textContent = t("screening.runBtnLabel");
      if (uploadQaSubnote) {
        uploadQaSubnote.textContent = hasWarn
          ? t("screening.submitBothWarnSubnote")
          : t("screening.submitBothOkSubnote");
      }
    } else if (leftReady && rightHas) {
      uploadModeSummary.textContent = t("screening.submitLeftOnlyBlockedRight");
      predictBtnLabel.textContent = t("screening.submitLeftOnlyBtn");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.submitLeftOnlyBlockedSubnote");
    } else if (rightReady && leftHas) {
      uploadModeSummary.textContent = t("screening.submitRightOnlyBlockedLeft");
      predictBtnLabel.textContent = t("screening.submitRightOnlyBtn");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.submitRightOnlyBlockedSubnote");
    } else if (leftReady) {
      uploadModeSummary.textContent = t("screening.submitLeftOnlyReady");
      predictBtnLabel.textContent = t("screening.submitLeftScreeningBtn");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.submitSubnote");
    } else if (rightReady) {
      uploadModeSummary.textContent = t("screening.submitRightOnlyReady");
      predictBtnLabel.textContent = t("screening.submitRightScreeningBtn");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.submitSubnote");
    } else if (leftHas || rightHas) {
      uploadModeSummary.textContent = t("screening.submitBothUnsuitable");
      predictBtnLabel.textContent = t("screening.submitReplaceBtn");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.submitReplaceSubnote");
    } else {
      uploadModeSummary.textContent = t("screening.submitDefault");
      predictBtnLabel.textContent = t("screening.runBtnLabel");
      if (uploadQaSubnote) uploadQaSubnote.textContent = t("screening.submitSubnote");
    }
  }

  function renderQaAssistantPanel(side, prefix) {
    const qaBadge = document.getElementById(`${prefix}-qa-badge`);
    const qaSummary = document.getElementById(`${prefix}-qa-summary`);
    const qaBody = document.getElementById(`${prefix}-qa-body`);
    const qaTbody = document.getElementById(`${prefix}-qa-params-tbody`);
    const qaIssuesBox = document.getElementById(`${prefix}-qa-issues-box`);
    const qaActionsRow = document.getElementById(`${prefix}-qa-actions-row`);
    const recaptureScreen = document.getElementById(`${prefix}-recapture-screen`);
    const attemptBadge = document.getElementById(`${prefix}-attempt-badge`);
    const recaptureDetail = document.getElementById(`${prefix}-recapture-detail`);
    const recaptureInstructions = document.getElementById(`${prefix}-recapture-instructions`);
    const gateRetakeBtn = document.getElementById(`${prefix}-gate-retake-btn`);
    const humanReviewBox = document.getElementById(`${prefix}-human-review-box`);
    const statusChip = document.getElementById(`${prefix}-upload-status`);
    const st = eyeState[side];

    if (operatorReviewCard) {
      operatorReviewCard.hidden = !(eyeState.left.unsuitableAttempts >= 2 || eyeState.right.unsuitableAttempts >= 2);
    }

    if (!st.file) {
      if (qaBadge) {
        qaBadge.textContent = st.retryLocked ? t("screening.humanReviewShort") : t("screening.notUploaded");
        qaBadge.className = `qa-badge ${st.retryLocked ? "qa-unsuitable" : "qa-neutral"}`;
      }
      if (qaSummary) {
        qaSummary.textContent = st.retryLocked
          ? t("screening.qaSummaryRetryLocked")
          : t(side === "left" ? "screening.qaSummaryLeft" : "screening.qaSummaryRight");
      }
      if (qaBody) qaBody.hidden = !st.retryLocked;
      if (recaptureScreen) recaptureScreen.hidden = true;
      if (humanReviewBox) humanReviewBox.hidden = !st.retryLocked;
      return;
    }

    if (st.qaChecking || !st.qa) {
      if (qaBadge) {
        qaBadge.textContent = t("screening.checkingQuality");
        qaBadge.className = "chip";
      }
      if (qaSummary) qaSummary.textContent = t("screening.checkingQualityWait");
      if (qaBody) qaBody.hidden = true;
      return;
    }

    if (st.qa.offline_pending) {
      if (qaBadge) {
        qaBadge.textContent = t("screening.qaOfflineBadge");
        qaBadge.className = "qa-badge qa-warning";
      }
      if (statusChip) {
        statusChip.textContent = t("screening.qaOfflineBadge");
        statusChip.className = "qa-badge qa-warning";
      }
      if (qaSummary) qaSummary.textContent = t("screening.qaOfflinePending");
      if (qaBody) qaBody.hidden = true;
      if (recaptureScreen) recaptureScreen.hidden = true;
      if (humanReviewBox) humanReviewBox.hidden = true;
      return;
    }

    const qa = st.qa;
    const asst = qa.assistant || {};
    const overall = String(qa.status || "GOOD").toUpperCase();
    if (qaBadge) {
      qaBadge.textContent = st.retryLocked
        ? t("screening.humanReviewShort")
        : `${tVal(overall)} (${Number(qa.processing_time_ms || 0).toFixed(0)} ms)`;
      qaBadge.className = `qa-badge ${badgeClassForText(overall)}`;
    }
    if (statusChip) {
      statusChip.textContent = st.retryLocked
        ? t("screening.humanReviewShort")
        : overall === "UNSUITABLE"
          ? t("screening.qaStatusBlocked")
          : overall === "WARNING"
            ? t("screening.qaStatusWarn")
            : t("screening.qaStatusGood");
      statusChip.className = `qa-badge ${badgeClassForText(overall)}`;
    }
    if (qaSummary) {
      qaSummary.textContent = qa.summary_note ? tVal(qa.summary_note) : t("screening.qaCompleteSummary");
    }
    if (qaBody) qaBody.hidden = false;

    if (qaTbody) {
      qaTbody.innerHTML = "";
      (asst.parameters || []).forEach((p) => {
        const tr = document.createElement("tr");
        tr.appendChild(makeElem("td", null, tVal(p.parameter)));
        const tdS = document.createElement("td");
        tdS.appendChild(makeElem("span", `qa-badge ${badgeClassForText(p.status_label || p.status)}`, tVal(p.status_label || p.status)));
        tr.appendChild(tdS);
        qaTbody.appendChild(tr);
      });
    }

    const explanations = asst.explanations && asst.explanations.length ? asst.explanations : (qa.detected_issues || []);
    const suggestions = asst.retake_suggestions && asst.retake_suggestions.length ? asst.retake_suggestions : (qa.recommendations || []);
    if (qaIssuesBox) {
      qaIssuesBox.innerHTML = "";
      if (overall === "WARNING" && (explanations.length > 0 || suggestions.length > 0)) {
        qaIssuesBox.hidden = false;
        qaIssuesBox.className = "callout callout-warn";
        if (explanations.length > 0) {
          qaIssuesBox.appendChild(makeElem("strong", null, t("screening.qaIssuesWarnTitle")));
          const ul = makeElem("ul", "bullet-list");
          explanations.forEach((msg) => ul.appendChild(makeElem("li", null, tVal(msg))));
          qaIssuesBox.appendChild(ul);
        }
        if (suggestions.length > 0) {
          const title = makeElem("strong", null, t("screening.qaSuggestedActionTitle"));
          title.style.display = "block";
          title.style.marginTop = "0.45rem";
          qaIssuesBox.appendChild(title);
          const ul2 = makeElem("ul", "bullet-list");
          suggestions.forEach((act) => ul2.appendChild(makeElem("li", null, tVal(act))));
          qaIssuesBox.appendChild(ul2);
        }
      } else {
        qaIssuesBox.hidden = true;
      }
    }

    if (recaptureScreen) {
      const isUnsuitable = overall === "UNSUITABLE";
      recaptureScreen.hidden = !isUnsuitable;
      if (isUnsuitable) {
        if (attemptBadge) attemptBadge.textContent = t("screening.qaAttemptBadge", { count: st.unsuitableAttempts });
        if (recaptureDetail) {
          recaptureDetail.textContent = explanations.length
            ? explanations.map((x) => tVal(x)).join(" ")
            : tVal(qa.summary_note || "Uploaded image failed technical validity checks.");
        }
        if (recaptureInstructions) {
          recaptureInstructions.innerHTML = "";
          if (suggestions.length > 0) {
            recaptureInstructions.appendChild(makeElem("strong", null, t("screening.qaRecaptureTitle")));
            const ul = document.createElement("ul");
            suggestions.forEach((act) => ul.appendChild(makeElem("li", null, tVal(act))));
            recaptureInstructions.appendChild(ul);
          }
        }
        if (gateRetakeBtn) gateRetakeBtn.hidden = st.retryLocked;
      }
    }

    if (humanReviewBox) {
      humanReviewBox.hidden = !st.retryLocked;
    }

    if (qaActionsRow) {
      qaActionsRow.hidden = overall !== "WARNING" || st.retryLocked;
    }
  }

  function setupEyeUploader(side, prefix) {
    const dropZone = document.getElementById(`${prefix}-drop-zone`);
    const fileInput = document.getElementById(`${prefix}-file-input`);
    const browseBtn = document.getElementById(`${prefix}-browse-btn`);
    const placeholder = document.getElementById(`${prefix}-drop-placeholder`);
    const previewWrap = document.getElementById(`${prefix}-preview-wrapper`);
    const imgPreview = document.getElementById(`${prefix}-image-preview`);
    const nameLabel = document.getElementById(`${prefix}-file-name`);
    const infoLabel = document.getElementById(`${prefix}-file-info`);
    const statusChip = document.getElementById(`${prefix}-upload-status`);
    const replaceBtn = document.getElementById(`${prefix}-replace-btn`);
    const replaceOnlyBtn = document.getElementById(`${prefix}-replace-only-btn`);
    const viewerControls = document.getElementById(`${prefix}-viewer-controls`);
    const zoomInBtn = document.getElementById(`${prefix}-zoom-in`);
    const zoomOutBtn = document.getElementById(`${prefix}-zoom-out`);
    const zoomLabel = document.getElementById(`${prefix}-zoom-label`);
    const rotLeftBtn = document.getElementById(`${prefix}-rotate-left`);
    const rotRightBtn = document.getElementById(`${prefix}-rotate-right`);
    const fullscreenBtn = document.getElementById(`${prefix}-fullscreen-btn`);
    const retakeBtn = document.getElementById(`${prefix}-retake-btn`);
    const gateRetakeBtn = document.getElementById(`${prefix}-gate-retake-btn`);
    let qaToken = 0;

    function applyEyeTransform() {
      const st = eyeState[side];
      imgPreview.style.transform = `scale(${st.zoom}) rotate(${st.rotation}deg)`;
      if (zoomLabel) zoomLabel.textContent = `${Math.round(st.zoom * 100)}%`;
    }

    function clearEye(resetCounters = false) {
      qaToken += 1;
      if (eyeState[side].objectUrl) {
        URL.revokeObjectURL(eyeState[side].objectUrl);
        eyeState[side].objectUrl = null;
      }
      eyeState[side].file = null;
      eyeState[side].qa = null;
      eyeState[side].qaChecking = false;
      eyeState[side].zoom = 1;
      eyeState[side].rotation = 0;
      if (resetCounters) {
        eyeState[side].unsuitableAttempts = 0;
        eyeState[side].retryLocked = false;
      }
      fileInput.value = "";
      imgPreview.removeAttribute("src");
      applyEyeTransform();
      previewWrap.hidden = true;
      placeholder.hidden = false;
      browseBtn.disabled = Boolean(eyeState[side].retryLocked);
      if (viewerControls) viewerControls.hidden = true;
      replaceBtn.hidden = true;
      statusChip.textContent = eyeState[side].retryLocked ? "Human Assessment Required" : "Awaiting Image";
      statusChip.className = eyeState[side].retryLocked ? "qa-badge qa-unsuitable" : "chip";
      renderQaAssistantPanel(side, prefix);
      updateSubmitState();
    }

    async function runQualityAssessment(file, token) {
      eyeState[side].qaChecking = true;
      eyeState[side].qa = null;
      statusChip.textContent = "Checking Quality…";
      statusChip.className = "chip";
      renderQaAssistantPanel(side, prefix);
      updateSubmitState();

      try {
        let resOk = true;
        let payload = null;
        if (window.NRNativeBridge && window.NRNativeBridge.isAndroidNative()) {
          payload = await window.NRNativeBridge.assessQualityNative(
            file,
            side,
            (cameraModelInput && cameraModelInput.value.trim()) || ""
          );
        } else {
          const fd = new FormData();
          fd.append("file", file);
          fd.append("camera_model", (cameraModelInput && cameraModelInput.value.trim()) || "");
          fd.append("eye_side", side === "left" ? "OS" : "OD");
          fd.append("track_unsuitable", "true");
          const res = await fetch("/api/quality-assess", { method: "POST", body: fd });
          resOk = res.ok;
          payload = await res.json();
        }
        if (token !== qaToken) return;
        if (!resOk || !payload) {
          eyeState[side].qa = {
            status: "UNSUITABLE",
            processable: false,
            processing_time_ms: 0,
            summary_note: payload.detail || "Uploaded image failed validity checks.",
            detected_issues: [payload.detail || "Invalid image file."],
            recommendations: ["Upload a supported and valid retinal image."],
            assistant: {
              overall_status: "UNSUITABLE",
              ready_for_analysis: false,
              parameters: [
                { parameter: "Focus / Blur", status_label: "Not Evaluated" },
                { parameter: "Brightness", status_label: "Not Evaluated" },
                { parameter: "Contrast", status_label: "Not Evaluated" },
                { parameter: "Field of view", status_label: "Not Evaluated" },
                { parameter: "Image validity", status_label: "Unsuitable" },
              ],
              explanations: ["Invalid image: The uploaded image cannot be processed reliably."],
              retake_suggestions: ["Upload a supported and valid retinal image"],
            },
          };
        } else {
          eyeState[side].qa = payload;
        }

        const qaStatus = String((eyeState[side].qa && eyeState[side].qa.status) || "UNSUITABLE").toUpperCase();
        if (qaStatus === "UNSUITABLE") {
          eyeState[side].unsuitableAttempts += 1;
          if (eyeState[side].unsuitableAttempts >= 2) {
            eyeState[side].retryLocked = true;
            browseBtn.disabled = true;
          }
          loadDashboard();
        } else {
          eyeState[side].unsuitableAttempts = 0;
          eyeState[side].retryLocked = false;
          browseBtn.disabled = false;
        }
      } catch (_) {
        if (token !== qaToken) return;
        eyeState[side].qa = {
          status: "PENDING_OFFLINE",
          offline_pending: true,
          processable: true,
          processing_time_ms: 0,
          summary_note: t("screening.qaOfflinePending"),
          detected_issues: [],
          recommendations: [],
          assistant: { offline_pending: true, parameters: [] },
        };
      } finally {
        if (token === qaToken) {
          eyeState[side].qaChecking = false;
          renderQaAssistantPanel(side, prefix);
          updateSubmitState();
        }
      }
    }

    function acceptFile(file) {
      clearError();
      if (!file) return;
      const eyeLabel = side === "left" ? t("table.leftEye") : t("table.rightEye");
      if (eyeState[side].retryLocked) {
        showError(t("errors.retryLockedErr", { eye: eyeLabel }));
        return;
      }
      const lower = file.name.toLowerCase();
      const okExt = lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png");
      const okMime = !file.type || ["image/jpeg", "image/jpg", "image/png"].includes(file.type.toLowerCase());
      if (!okExt || !okMime) {
        statusChip.textContent = t("errors.unsupportedFormatBadge");
        statusChip.className = "qa-badge qa-unsuitable";
        showError(t("errors.unsupportedFormatErr", { eye: eyeLabel }));
        return;
      }
      if (file.size === 0) {
        statusChip.textContent = t("errors.emptyFileBadge");
        statusChip.className = "qa-badge qa-unsuitable";
        showError(t("errors.emptyFileErr", { eye: eyeLabel }));
        return;
      }
      if (file.size > MAX_BYTES) {
        statusChip.textContent = t("errors.exceedsLimitBadge");
        statusChip.className = "qa-badge qa-unsuitable";
        showError(t("errors.exceedsLimitErr", { eye: eyeLabel }));
        return;
      }

      qaToken += 1;
      const myToken = qaToken;
      if (eyeState[side].objectUrl) URL.revokeObjectURL(eyeState[side].objectUrl);
      eyeState[side].file = file;
      eyeState[side].zoom = 1;
      eyeState[side].rotation = 0;
      applyEyeTransform();

      const url = URL.createObjectURL(file);
      eyeState[side].objectUrl = url;
      imgPreview.onload = () => {
        const kb = (file.size / 1024).toFixed(1);
        infoLabel.textContent = `${imgPreview.naturalWidth}×${imgPreview.naturalHeight} px · ${kb} KB`;
      };
      imgPreview.src = url;
      nameLabel.textContent = file.name;
      infoLabel.textContent = `${(file.size / 1024).toFixed(1)} KB`;
      placeholder.hidden = true;
      previewWrap.hidden = false;
      if (viewerControls) viewerControls.hidden = false;
      replaceBtn.hidden = false;
      runQualityAssessment(file, myToken);
    }

    if (zoomInBtn) {
      zoomInBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        eyeState[side].zoom = Math.min(2.5, Number((eyeState[side].zoom + 0.25).toFixed(2)));
        applyEyeTransform();
      });
    }
    if (zoomOutBtn) {
      zoomOutBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        eyeState[side].zoom = Math.max(0.75, Number((eyeState[side].zoom - 0.25).toFixed(2)));
        applyEyeTransform();
      });
    }
    if (rotLeftBtn) {
      rotLeftBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        eyeState[side].rotation = (eyeState[side].rotation - 90) % 360;
        applyEyeTransform();
      });
    }
    if (rotRightBtn) {
      rotRightBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        eyeState[side].rotation = (eyeState[side].rotation + 90) % 360;
        applyEyeTransform();
      });
    }
    if (fullscreenBtn) {
      fullscreenBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!eyeState[side].objectUrl) return;
        openLightbox(
          eyeState[side].objectUrl,
          t("errors.eyePreviewTitle", { eye: side === "left" ? t("table.leftEye") : t("table.rightEye") }),
          `${nameLabel.textContent} · ${infoLabel.textContent}`,
          eyeState[side].rotation
        );
      });
    }
    if (replaceOnlyBtn) {
      replaceOnlyBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        fileInput.click();
      });
    }
    if (retakeBtn) {
      retakeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!eyeState[side].retryLocked) fileInput.click();
      });
    }
    if (gateRetakeBtn) {
      gateRetakeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!eyeState[side].retryLocked) fileInput.click();
      });
    }

    browseBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (!eyeState[side].retryLocked) fileInput.click();
    });
    dropZone.addEventListener("click", () => {
      if (!eyeState[side].file && !eyeState[side].retryLocked) fileInput.click();
    });
    dropZone.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) acceptFile(fileInput.files[0]);
    });
    ["dragenter", "dragover"].forEach((evt) => {
      dropZone.addEventListener(evt, (ev) => {
        ev.preventDefault();
        dropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropZone.addEventListener(evt, (ev) => {
        ev.preventDefault();
        dropZone.classList.remove("drag-over");
      });
    });
    dropZone.addEventListener("drop", (ev) => {
      const files = ev.dataTransfer && ev.dataTransfer.files;
      if (files && files[0]) acceptFile(files[0]);
    });
    replaceBtn.addEventListener("click", () => clearEye());

    return { clearEye };
  }

  const leftUploader = setupEyeUploader("left", "left");
  const rightUploader = setupEyeUploader("right", "right");

  function resetScreeningWorkspace() {
    clearError();
    activeOfflineDraftId = null;
    if (offlineDraftNotice) {
      offlineDraftNotice.hidden = true;
      offlineDraftNotice.textContent = "";
    }
    if (patientConsentInput) patientConsentInput.checked = false;
    leftUploader.clearEye(true);
    rightUploader.clearEye(true);
    bilateralResults.hidden = true;
    currentBilateral = null;
    leftResultMount.innerHTML = "";
    rightResultMount.innerHTML = "";
    comparisonTbody.innerHTML = "";
    if (operatorReviewCard) operatorReviewCard.hidden = true;
    if (operatorReviewStatus) operatorReviewStatus.textContent = "";
    if (patientTimelineCard) patientTimelineCard.hidden = true;
    if (patientTimelineList) patientTimelineList.innerHTML = "";
    if (reportsExportActiveBtn) reportsExportActiveBtn.disabled = true;
    if (reportsActivePreview) {
      reportsActivePreview.hidden = true;
      reportsActivePreview.innerHTML = "";
    }
    if (reportsActiveStatus) {
      reportsActiveStatus.textContent = t("reports.noActiveSession");
    }
    updateSubmitState();
  }

  resetAllBtn.addEventListener("click", resetScreeningWorkspace);
  uploadAnotherBtn.addEventListener("click", () => {
    resetScreeningWorkspace();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  function setLoading(loading) {
    if (loading) {
      predictBtn.disabled = true;
    } else {
      updateSubmitState();
    }
    predictSpinner.hidden = !loading;
    if (loading) {
      predictBtnLabel.textContent = t("history.status.PENDING_AI_ANALYSIS").includes("AI") ? `${t("screening.runBtnLabel")}…` : t("screening.checkingQuality");
    }
  }

  function makeElem(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function renderEyeResultCard(mountEl, eyeCode, eyeTitle, eyeData) {
    mountEl.innerHTML = "";
    const card = makeElem("article", `card eye-result-card ${eyeCode === "OS" ? "eye-os" : "eye-od"}`);

    const header = makeElem("div", "eye-card-header");
    const hLeft = document.createElement("div");
    hLeft.appendChild(makeElem("span", `eye-tag ${eyeCode === "OS" ? "eye-tag-os" : "eye-tag-od"}`, eyeTitle));
    hLeft.appendChild(makeElem("h2", null, t(eyeCode === "OS" ? "table.leftEye" : "table.rightEye")));
    header.appendChild(hLeft);

    const status = String((eyeData && eyeData.status) || "NOT_PROVIDED");
    if (!eyeData || !eyeData.provided || status === "NOT_PROVIDED") {
      header.appendChild(makeElem("span", "qa-badge qa-neutral", tVal("Not Provided")));
      card.appendChild(header);
      const box = makeElem("div", "not-provided-box");
      box.appendChild(makeElem("strong", null, `${eyeTitle}: ${tVal("Not Provided")}`));
      box.appendChild(
        makeElem(
          "p",
          "muted small-note",
          t("reports.item6")
        )
      );
      card.appendChild(box);
      mountEl.appendChild(card);
      return;
    }

    if (status === "FAILED") {
      header.appendChild(makeElem("span", "qa-badge qa-unsuitable", tVal("Analysis Failed")));
      card.appendChild(header);
      const failBox = makeElem("div", "callout callout-danger");
      failBox.appendChild(makeElem("strong", null, `${eyeTitle} — ${tVal("Image Unsuitable / Failed")}`));
      failBox.appendChild(makeElem("p", "callout-sub", tVal(eyeData.error || "Uploaded image failed technical validity checks.")));
      card.appendChild(failBox);
      mountEl.appendChild(card);
      return;
    }

    const res = eyeData.result || {};
    const dr = res.dr_screening || {};
    const conf = res.confidence_analysis || {};
    const cal = conf.calibration_info || {};
    const qa = res.quality_assessment || {};
    const rel = res.reliability_assessment || {};
    const xai = res.explainability || {};
    const vis = xai.visualizations || null;

    if (dr.status_code === "DR_DETECTED") card.classList.add("result-detected");
    else if (dr.status_code === "NO_DR_DETECTED") card.classList.add("result-nodr");
    else card.classList.add("result-uncertain");

    header.appendChild(makeElem("span", `qa-badge ${badgeClassForText(dr.status)}`, tVal(dr.status || "Uncertain")));
    card.appendChild(header);

    // 1. Dedicated DR Screening vs No-DR / Grade Summary
    const drPanel = makeElem("div", "sub-panel");
    drPanel.appendChild(makeElem("p", "eyebrow", t("screening.resultBinaryEyebrow")));
    const gradeRow = makeElem("div", "prediction-title-row");
    const gradeBadge = makeElem("span", `grade-badge grade-${res.predicted_class ?? 0}`, String(res.predicted_class ?? "—"));
    gradeRow.appendChild(gradeBadge);
    const gradeTextWrap = document.createElement("div");
    gradeTextWrap.appendChild(makeElem("h3", null, t("screening.resultPredictedGrade", { label: tVal(res.predicted_label || "N/A") })));
    const mi = res.model_info || {};
    gradeTextWrap.appendChild(
      makeElem(
        "span",
        "muted small-note",
        t("screening.resultMetaLine", { ref: res.prediction_id || "—", runtime: mi.runtime || "Windows Local", model: mi.model_version || "EfficientNet-B0" })
      )
    );
    gradeTextWrap.appendChild(
      makeElem("div", "muted small-note", t("screening.resultResearchNotice"))
    );
    gradeRow.appendChild(gradeTextWrap);
    drPanel.appendChild(gradeRow);

    const scoreTiles = makeElem("div", "qa-grid");
    const tBin = makeElem("div", "qa-card");
    tBin.appendChild(makeElem("div", "qa-card-title", t("screening.resultCombinedDrScore")));
    tBin.appendChild(
      makeElem(
        "div",
        "rel-card-val",
        `${Number(dr.binary_dr_percentage || 0).toFixed(2)}% (P(1..4): ${Number(dr.multiclass_dr_percentage || 0).toFixed(2)}%)`
      )
    );
    tBin.appendChild(makeElem("p", "qa-card-exp", t("screening.resultCombinedDrSub")));

    const tNoDr = makeElem("div", "qa-card");
    tNoDr.appendChild(makeElem("div", "qa-card-title", t("screening.resultNoDrProb")));
    tNoDr.appendChild(makeElem("div", "rel-card-val", `${Number(res.no_dr_percentage || 0).toFixed(2)}%`));
    tNoDr.appendChild(makeElem("p", "qa-card-exp", t("screening.resultNoDrSub")));
    scoreTiles.appendChild(tBin);
    scoreTiles.appendChild(tNoDr);
    drPanel.appendChild(scoreTiles);

    if (dr.reasons && dr.reasons.length) {
      const ul = makeElem("ul", "bullet-list");
      dr.reasons.forEach((r) => ul.appendChild(makeElem("li", null, tVal(r))));
      drPanel.appendChild(ul);
    }
    card.appendChild(drPanel);

    // 2. Five-Class Softmax Bars
    const probBlock = makeElem("div", "sub-panel");
    const pbHead = makeElem("div", "card-head-row");
    pbHead.appendChild(makeElem("h3", null, t("screening.resultProbHeading")));
    pbHead.appendChild(makeElem("span", "muted small-note", cal.calibrated ? t("screening.resultCalibratedT", { temp: Number(cal.temperature).toFixed(4) }) : t("screening.resultUncalibrated")));
    probBlock.appendChild(pbHead);

    const barsWrap = makeElem("div", "prob-bars");
    (res.class_scores || []).forEach((item) => {
      const row = makeElem("div", "prob-row");
      row.appendChild(makeElem("span", "prob-label", `${item.class_id}: ${tVal(item.label)}`));
      const track = makeElem("div", "prob-track");
      const fill = makeElem("div", "prob-fill");
      fill.style.width = `${Math.max(0, Math.min(100, Number(item.percentage || 0)))}%`;
      fill.style.backgroundColor = GRADE_COLORS[item.class_id] || "#0f4c81";
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(makeElem("span", "prob-pct", `${Number(item.percentage || 0).toFixed(2)}%`));
      barsWrap.appendChild(row);
    });
    probBlock.appendChild(barsWrap);
    card.appendChild(probBlock);

    // 3. Grad-CAM & Visual Inspection
    const xaiBlock = makeElem("div", "sub-panel");
    const xaiHead = makeElem("div", "card-head-row");
    xaiHead.appendChild(makeElem("h3", null, t("screening.resultXaiHeading")));
    xaiHead.appendChild(makeElem("span", "chip", xai.cam_valid ? t("screening.resultXaiReady") : t("screening.resultXaiLimited")));
    xaiBlock.appendChild(xaiHead);

    if (vis && (vis.overlay || vis.original_image)) {
      const tabs = makeElem("div", "xai-tabs");
      const modes = [
        ["overlay", t("screening.resultTabOverlay")],
        ["heatmap", t("screening.resultTabHeatmap")],
        ["original", t("screening.resultTabOriginal")],
        ["sidebyside", t("screening.resultTabSideBySide")],
      ];
      const singleStage = makeElem("div", "xai-stage");
      const singleFig = makeElem("figure", "xai-figure");
      const singleImg = document.createElement("img");
      singleImg.alt = `${eyeTitle} Grad-CAM`;
      const singleCap = makeElem("figcaption", "muted");
      singleFig.appendChild(singleImg);
      singleFig.appendChild(singleCap);
      singleStage.appendChild(singleFig);

      const sbsStage = makeElem("div", "xai-sidebyside");
      sbsStage.hidden = true;
      const figOrig = makeElem("figure", "xai-figure");
      const imgOrig = document.createElement("img");
      imgOrig.src = vis.original_image || "";
      imgOrig.alt = `${eyeTitle} original`;
      figOrig.appendChild(imgOrig);
      figOrig.appendChild(makeElem("figcaption", "muted", t("screening.resultTabOriginal")));
      const figOvl = makeElem("figure", "xai-figure");
      const imgOvl = document.createElement("img");
      imgOvl.src = vis.overlay || "";
      imgOvl.alt = `${eyeTitle} Grad-CAM overlay`;
      figOvl.appendChild(imgOvl);
      figOvl.appendChild(makeElem("figcaption", "muted", t("screening.resultTabOverlay")));
      sbsStage.appendChild(figOrig);
      sbsStage.appendChild(figOvl);

      const dims = xai.dimensions ? `${xai.dimensions.width}×${xai.dimensions.height} px` : "";
      function setEyeMode(m) {
        tabs.querySelectorAll(".xai-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
        if (m === "sidebyside") {
          singleStage.hidden = true;
          sbsStage.hidden = false;
        } else {
          sbsStage.hidden = true;
          singleStage.hidden = false;
          if (m === "heatmap") {
            singleImg.src = vis.heatmap || "";
            singleCap.textContent = t("screening.resultCapHeatmap", { dims });
          } else if (m === "original") {
            singleImg.src = vis.original_image || "";
            singleCap.textContent = t("screening.resultCapOriginal", { dims });
          } else {
            singleImg.src = vis.overlay || "";
            singleCap.textContent = t("screening.resultCapOverlay", { layer: xai.target_layer || "features[-1]", dims });
          }
        }
      }

      modes.forEach(([mKey, mLabel]) => {
        const b = makeElem("button", `xai-tab${mKey === "overlay" ? " active" : ""}`, mLabel);
        b.type = "button";
        b.dataset.mode = mKey;
        b.addEventListener("click", () => setEyeMode(mKey));
        tabs.appendChild(b);
      });
      const fsBtn = makeElem("button", "xai-tab", t("screening.fullscreen"));
      fsBtn.type = "button";
      fsBtn.addEventListener("click", () => {
        const src = !sbsStage.hidden ? (vis.overlay || vis.original_image) : singleImg.src;
        openLightbox(src, `${eyeTitle} — ${t("screening.lightboxTitle")}`, singleCap.textContent || `${dims}`);
      });
      tabs.appendChild(fsBtn);
      setEyeMode("overlay");

      xaiBlock.appendChild(tabs);
      xaiBlock.appendChild(singleStage);
      xaiBlock.appendChild(sbsStage);
    } else {
      xaiBlock.appendChild(
        makeElem(
          "p",
          "muted small-note",
          t("screening.resultGradcamNote")
        )
      );
    }
    xaiBlock.appendChild(
      makeElem(
        "p",
        "qa-disclaimer",
        t("screening.resultGradcamNote")
      )
    );
    card.appendChild(xaiBlock);

    // 4. Confidence, Uncertainty & Technical Image Quality Assessment
    const relBlock = makeElem("div", "sub-panel");
    const relHead = makeElem("div", "card-head-row");
    relHead.appendChild(makeElem("h3", null, t("screening.resultRelHeading")));
    relHead.appendChild(makeElem("span", `qa-badge ${badgeClassForText(rel.status)}`, tVal(rel.status || "Caution")));
    relBlock.appendChild(relHead);

    const relGrid = makeElem("div", "qa-grid");
    const c1 = makeElem("div", "qa-card");
    c1.appendChild(makeElem("div", "qa-card-title", t("screening.resultConfUncTitle")));
    c1.appendChild(makeElem("div", "rel-card-val", tVal(conf.confidence_category || "—")));
    c1.appendChild(makeElem("p", "qa-card-exp", `${tVal(conf.uncertainty_level || "—")} · Entropy=${Number(conf.normalized_entropy || 0).toFixed(3)}`));
    const c2 = makeElem("div", "qa-card");
    c2.appendChild(makeElem("div", "qa-card-title", t("screening.resultMarginQaTitle")));
    c2.appendChild(makeElem("div", "rel-card-val", t("screening.resultMarginVal", { pct: (Number(conf.top_two_margin || 0) * 100).toFixed(2) })));
    c2.appendChild(makeElem("p", "qa-card-exp", t("screening.resultTechQaLine", { status: tVal(qa.status || "N/A"), ms: Number(qa.processing_time_ms || 0).toFixed(1) })));
    relGrid.appendChild(c1);
    relGrid.appendChild(c2);
    relBlock.appendChild(relGrid);

    const qaAsst = qa.assistant || {};
    const qaParams = qaAsst.parameters || [];
    if (qaParams.length > 0) {
      const qaTableWrap = makeElem("div", "table-wrap");
      const qTable = makeElem("table", "metrics-table qa-param-table");
      const qHead = document.createElement("thead");
      const qTr = document.createElement("tr");
      qTr.appendChild(makeElem("th", null, t("screening.qaParamCol")));
      qTr.appendChild(makeElem("th", null, t("screening.qaStatusCol")));
      qTr.appendChild(makeElem("th", null, t("screening.qaDetailCol")));
      qHead.appendChild(qTr);
      const qBody = document.createElement("tbody");
      qaParams.forEach((p) => {
        const tr = document.createElement("tr");
        tr.appendChild(makeElem("td", null, tVal(p.parameter)));
        const tdS = document.createElement("td");
        tdS.appendChild(makeElem("span", `qa-badge ${badgeClassForText(p.status_label || p.status)}`, tVal(p.status_label || p.status)));
        tr.appendChild(tdS);
        const det = (p.explanations && p.explanations.length) ? p.explanations.map((x) => tVal(x)).join(" ") : tVal(p.detail || "—");
        tr.appendChild(makeElem("td", "small-note muted", det));
        qBody.appendChild(tr);
      });
      qTable.appendChild(qHead);
      qTable.appendChild(qBody);
      qaTableWrap.appendChild(qTable);
      relBlock.appendChild(qaTableWrap);
    }

    const qaIssues = (qaAsst.explanations && qaAsst.explanations.length) ? qaAsst.explanations : (qa.detected_issues || []);
    const qaActions = (qaAsst.retake_suggestions && qaAsst.retake_suggestions.length) ? qaAsst.retake_suggestions : (qa.recommendations || []);
    if (qaIssues.length > 0 || qaActions.length > 0) {
      const qaBox = makeElem("div", "callout callout-warn");
      if (qaIssues.length > 0) {
        qaBox.appendChild(makeElem("strong", null, t("screening.resultQaProblemsTitle")));
        const ul = makeElem("ul", "bullet-list");
        qaIssues.forEach((iss) => ul.appendChild(makeElem("li", null, tVal(iss))));
        qaBox.appendChild(ul);
      }
      if (qaActions.length > 0) {
        const recTitle = makeElem("strong", null, t("screening.resultQaRetakeTitle"));
        recTitle.style.display = "block";
        recTitle.style.marginTop = "0.4rem";
        qaBox.appendChild(recTitle);
        const ulRec = makeElem("ul", "bullet-list");
        qaActions.forEach((act) => ulRec.appendChild(makeElem("li", null, tVal(act))));
        qaBox.appendChild(ulRec);
      }
      relBlock.appendChild(qaBox);
    }
    relBlock.appendChild(makeElem("p", "qa-disclaimer", `${rel.recommended_action ? tVal(rel.recommended_action) + " " : ""}${t("screening.qaDisclaimer")}`));
    card.appendChild(relBlock);

    mountEl.appendChild(card);
  }

  function renderBilateralResults(data) {
    currentBilateral = data;
    bilateralResults.hidden = false;

    const pinfo = data.patient_info || {};
    resScreeningRef.textContent = `Ref: ${data.screening_id || "—"}`;
    resOverallBadge.textContent = tVal(data.overall_status || "Completed");
    resOverallBadge.className = `qa-badge ${badgeClassForText(data.overall_status)}`;

    const metaParts = [
      `Record ID: ${pinfo.patient_id || "—"}`,
      pinfo.patient_name ? `Name: ${pinfo.patient_name}` : null,
      pinfo.age ? `Age: ${pinfo.age}` : null,
      pinfo.gender ? `Gender: ${pinfo.gender}` : null,
      `Date: ${pinfo.screening_date || "—"}`,
      pinfo.notes ? `Notes: ${pinfo.notes}` : null,
    ].filter(Boolean);
    resPatientMeta.textContent = metaParts.join(" · ");

    comparisonTbody.innerHTML = "";
    (data.comparison || []).forEach((row) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeElem("td", null, tVal(row.parameter || "")));
      const tdLeft = document.createElement("td");
      const tdRight = document.createElement("td");
      if (row.key === "dr_outcome" || row.key === "image_quality" || row.key === "reliability") {
        tdLeft.appendChild(makeElem("span", `qa-badge ${badgeClassForText(row.left_eye)}`, tVal(row.left_eye)));
        tdRight.appendChild(makeElem("span", `qa-badge ${badgeClassForText(row.right_eye)}`, tVal(row.right_eye)));
      } else {
        tdLeft.textContent = tVal(row.left_eye || "Not Provided");
        tdRight.textContent = tVal(row.right_eye || "Not Provided");
      }
      tr.appendChild(tdLeft);
      tr.appendChild(tdRight);
      comparisonTbody.appendChild(tr);
    });

    renderEyeResultCard(leftResultMount, "OS", t("screening.leftTag"), data.left_eye);
    renderEyeResultCard(rightResultMount, "OD", t("screening.rightTag"), data.right_eye);

    // Longitudinal Patient Timeline (only shown when real DB records exist)
    if (patientTimelineCard && patientTimelineList) {
      const timeline = data.patient_timeline || [];
      patientTimelineList.innerHTML = "";
      if (timeline.length > 1) {
        patientTimelineCard.hidden = false;
        timeline.forEach((entry) => {
          const item = makeElem("div", "timeline-item");
          const leftDiv = document.createElement("div");
          leftDiv.appendChild(makeElem("strong", null, `${entry.screening_date} · ${entry.screening_id}`));
          leftDiv.appendChild(
            makeElem(
              "div",
              "muted small-note",
              `OS: ${entry.left_outcome} (QA: ${entry.left_qa_status || "—"}) · OD: ${entry.right_outcome} (QA: ${entry.right_qa_status || "—"})`
            )
          );
          item.appendChild(leftDiv);
          if (entry.screening_id === data.screening_id) {
            item.appendChild(makeElem("span", "chip", t("screening.currentVisit")));
          } else {
            const openBtn = makeElem("button", "btn btn-secondary btn-sm", t("screening.openVisit"));
            openBtn.type = "button";
            openBtn.addEventListener("click", () => viewStoredScreening(entry.screening_id));
            item.appendChild(openBtn);
          }
          patientTimelineList.appendChild(item);
        });
      } else {
        patientTimelineCard.hidden = true;
      }
    }

    if (reportsExportActiveBtn) reportsExportActiveBtn.disabled = false;
    if (reportsActiveStatus) {
      reportsActiveStatus.textContent = t("reports.activeSessionReady", { id: data.screening_id, status: tVal(data.overall_status) });
    }
    if (reportsActivePreview) {
      reportsActivePreview.hidden = false;
      reportsActivePreview.innerHTML = "";
      const lo = data.left_eye || {};
      const ro = data.right_eye || {};
      const lTxt = lo.status === "COMPLETED" ? `${tVal(lo.result.predicted_label)} (${tVal((lo.result.quality_assessment || {}).status || "—")})` : tVal(lo.label || "Not Provided");
      const rTxt = ro.status === "COMPLETED" ? `${tVal(ro.result.predicted_label)} (${tVal((ro.result.quality_assessment || {}).status || "—")})` : tVal(ro.label || "Not Provided");
      [
        [t("table.screeningId"), data.screening_id || "—"],
        [t("table.recordId"), pinfo.patient_id || "—"],
        [t("table.overallStatus"), tVal(data.overall_status || "—")],
        [t("table.leftEye"), lTxt],
        [t("table.rightEye"), rTxt],
      ].forEach(([k, v]) => {
        const row = makeElem("div", "metric-row");
        row.appendChild(makeElem("span", null, k));
        row.appendChild(makeElem("strong", null, v));
        reportsActivePreview.appendChild(row);
      });
    }
    bilateralResults.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function prepareSubmissionFile(side) {
    const st = eyeState[side];
    if (!st.file || !isEyeReady(side)) return null;
    const normRot = ((st.rotation % 360) + 360) % 360;
    if (normRot === 0) return st.file;

    // Render clinician-rotated orientation into a PNG File before upload
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        const swap = normRot === 90 || normRot === 270;
        canvas.width = swap ? img.naturalHeight : img.naturalWidth;
        canvas.height = swap ? img.naturalWidth : img.naturalHeight;
        const ctx = canvas.getContext("2d");
        ctx.translate(canvas.width / 2, canvas.height / 2);
        ctx.rotate((normRot * Math.PI) / 180);
        ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);
        canvas.toBlob(
          (blob) => {
            if (!blob) {
              resolve(st.file);
              return;
            }
            const baseName = st.file.name.replace(/\.[^.]+$/, "");
            resolve(new File([blob], `${baseName}_rot${normRot}.png`, { type: "image/png" }));
          },
          "image/png",
          0.95
        );
      };
      img.onerror = () => resolve(st.file);
      img.src = st.objectUrl || "";
    });
  }

  async function executeBilateralPrediction() {
    clearError();
    setLoading(true);
    try {
      const [leftFile, rightFile] = await Promise.all([
        prepareSubmissionFile("left"),
        prepareSubmissionFile("right"),
      ]);
      if (!leftFile && !rightFile) {
        throw new Error(t("errors.noValidEye"));
      }

      const pInfo = {
        patient_id: (patientIdInput && patientIdInput.value) || "",
        patient_name: (patientNameInput && patientNameInput.value) || "",
        age: (patientAgeInput && patientAgeInput.value) || "",
        gender: (patientGenderInput && patientGenderInput.value) || "",
        screening_date: (screeningDateInput && screeningDateInput.value) || "",
        camera_model: (cameraModelInput && cameraModelInput.value.trim()) || "",
        notes: (patientNotesInput && patientNotesInput.value) || "",
      };

      const isAndroid = Boolean(window.NRNativeBridge && window.NRNativeBridge.isAndroidNative());
      const internetOffline = navigator.onLine === false;
      let payload;

      if (isAndroid) {
        payload = await window.NRNativeBridge.predictBilateralNative({
          leftFile,
          rightFile,
          patientInfo: pInfo,
          localScreeningId: activeOfflineDraftId || "",
        });
      } else {
        const fd = new FormData();
        if (leftFile) fd.append("left_file", leftFile);
        if (rightFile) fd.append("right_file", rightFile);
        fd.append("patient_id", pInfo.patient_id);
        fd.append("patient_name", pInfo.patient_name);
        fd.append("age", pInfo.age);
        fd.append("gender", pInfo.gender);
        fd.append("screening_date", pInfo.screening_date);
        fd.append("camera_model", pInfo.camera_model);
        fd.append("notes", pInfo.notes);
        if (activeOfflineDraftId) fd.append("local_screening_id", activeOfflineDraftId);

        const endpoint = internetOffline ? "/api/offline/predict-bilateral" : "/api/predict-bilateral";
        const res = await fetch(endpoint, { method: "POST", body: fd });
        payload = await res.json();
        if (!res.ok) throw new Error(tVal(payload.detail || "") || t("errors.bilateralFailed"));
      }

      // Persist complete result locally in IndexedDB whenever offline or Android native so history + PDF survive restart
      if (window.NRIndexedDB && (internetOffline || isAndroid || activeOfflineDraftId)) {
        const saved = await window.NRIndexedDB.saveOfflineScreening({
          local_screening_id: activeOfflineDraftId,
          consent_given: Boolean(patientConsentInput && patientConsentInput.checked),
          patient_info: payload.patient_info || pInfo,
          left_file: leftFile,
          right_file: rightFile,
          sync_status: isAndroid ? "OFFLINE_AI_COMPLETED" : "FULLY_SYNCED",
        });
        await window.NRIndexedDB.patchOfflineScreening(saved.local_screening_id, (r) => ({
          ...r,
          ai_status: "COMPLETED",
          server_screening_id: isAndroid ? null : (payload.screening_id || null),
          server_result: payload,
          synced_at_utc: isAndroid ? null : new Date().toISOString(),
        }));
      }

      renderBilateralResults(payload);
      await refreshOfflineMetricsAndTable();
      loadDashboard();
      loadHistoryAndReports();
    } catch (err) {
      showError(tVal(err instanceof Error ? err.message : "") || t("errors.bilateralFailed"));
    } finally {
      setLoading(false);
    }
  }

  if (operatorReviewSubmitBtn) {
    operatorReviewSubmitBtn.addEventListener("click", async () => {
      operatorReviewSubmitBtn.disabled = true;
      if (operatorReviewStatus) operatorReviewStatus.textContent = t("screening.opSaving");
      try {
        const body = {
          operator_id: (operatorIdInput && operatorIdInput.value.trim()) || "",
          outcome: (operatorOutcomeSelect && operatorOutcomeSelect.value) || "Human Assessment Required — Referred to Ophthalmologist",
          review_notes: (operatorNotesInput && operatorNotesInput.value.trim()) || "",
          left_unsuitable_attempts: eyeState.left.unsuitableAttempts,
          right_unsuitable_attempts: eyeState.right.unsuitableAttempts,
          patient_info: {
            patient_id: (patientIdInput && patientIdInput.value.trim()) || "",
            patient_name: (patientNameInput && patientNameInput.value.trim()) || "",
            age: (patientAgeInput && patientAgeInput.value) || "",
            gender: (patientGenderInput && patientGenderInput.value) || "",
            screening_date: (screeningDateInput && screeningDateInput.value) || "",
            camera_model: (cameraModelInput && cameraModelInput.value.trim()) || "",
            notes: (patientNotesInput && patientNotesInput.value.trim()) || "",
          },
        };
        const res = await fetch("/api/screenings/operator-review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(tVal(data.detail || "") || t("errors.operatorFailed"));
        if (operatorReviewStatus) {
          operatorReviewStatus.textContent = t("screening.opSaved", { id: data.screening_id });
        }
        loadDashboard();
        loadHistoryAndReports();
      } catch (err) {
        if (operatorReviewStatus) {
          operatorReviewStatus.textContent = tVal(err instanceof Error ? err.message : "") || t("errors.operatorFailed");
        }
      } finally {
        operatorReviewSubmitBtn.disabled = false;
      }
    });
  }

  function openConfirmationModal() {
    if (!confirmModal || !confirmModalBody) {
      executeBilateralPrediction();
      return;
    }
    confirmModalBody.innerHTML = "";
    const recId = (patientIdInput && patientIdInput.value.trim()) || t("screening.confirmAutoGen");
    const sDate = (screeningDateInput && screeningDateInput.value) || new Date().toISOString().slice(0, 10);
    confirmModalBody.appendChild(
      makeElem("p", "muted small-note", t("screening.confirmMetaLine", { id: recId, date: sDate }))
    );

    const summaryBox = makeElem("div", "metric-box");
    const describeEye = (side, label) => {
      const st = eyeState[side];
      if (!st.file) return `${label}: ${t("screening.confirmNotProvided")}`;
      const q = (st.qa && st.qa.status) || "GOOD";
      if (q === "UNSUITABLE") return `${label}: ${t("screening.confirmUnsuitableBlocked")}`;
      const rotNote = st.rotation % 360 !== 0 ? t("screening.confirmRotated", { deg: st.rotation }) : "";
      return `${label}: ${st.file.name} (${tVal(q)}${rotNote})`;
    };
    const r1 = makeElem("div", "metric-row");
    r1.appendChild(makeElem("span", null, t("table.leftEye")));
    r1.appendChild(makeElem("strong", null, describeEye("left", "OS")));
    const r2 = makeElem("div", "metric-row");
    r2.appendChild(makeElem("span", null, t("table.rightEye")));
    r2.appendChild(makeElem("strong", null, describeEye("right", "OD")));
    summaryBox.appendChild(r1);
    summaryBox.appendChild(r2);
    confirmModalBody.appendChild(summaryBox);

    const anyWarn =
      (isEyeReady("left") && eyeState.left.qa && eyeState.left.qa.status === "WARNING") ||
      (isEyeReady("right") && eyeState.right.qa && eyeState.right.qa.status === "WARNING");
    if (anyWarn) {
      const warnNote = makeElem("div", "callout callout-warn");
      warnNote.appendChild(makeElem("strong", null, t("screening.confirmWarnTitle")));
      warnNote.appendChild(makeElem("p", "callout-sub", t("screening.confirmWarnBody")));
      confirmModalBody.appendChild(warnNote);
    }

    const disc = makeElem("div", "callout callout-danger");
    disc.appendChild(makeElem("strong", null, t("screening.confirmNoticeTitle")));
    disc.appendChild(makeElem("p", "callout-sub", t("screening.confirmNoticeBody")));
    confirmModalBody.appendChild(disc);
    confirmModal.hidden = false;
  }

  if (confirmModalClose) confirmModalClose.addEventListener("click", () => { confirmModal.hidden = true; });
  if (confirmModalCancel) confirmModalCancel.addEventListener("click", () => { confirmModal.hidden = true; });
  if (confirmModal) {
    confirmModal.addEventListener("click", (ev) => {
      if (ev.target === confirmModal) confirmModal.hidden = true;
    });
  }
  if (confirmModalProceed) {
    confirmModalProceed.addEventListener("click", () => {
      confirmModal.hidden = true;
      executeBilateralPrediction();
    });
  }

  predictBtn.addEventListener("click", () => {
    if (patientConsentInput && !patientConsentInput.checked) {
      showError(t("screening.consentRequired"));
      patientConsentInput.focus();
      return;
    }
    if (!(isEyeServerAnalyzable("left") || isEyeServerAnalyzable("right"))) return;
    openConfirmationModal();
  });

  async function downloadBilateralPdf(payloadObj, leftFileObj, rightFileObj, triggerBtn) {
    if (!payloadObj) return;
    if (payloadObj.offline_pending || payloadObj.sync_status === "PENDING_AI_ANALYSIS") {
      showError(t("reports.offlinePdfDisabled"));
      return;
    }
    clearError();
    const origText = triggerBtn ? triggerBtn.textContent : "";
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = t("reports.generatingPdf");
    }
    try {
      const lang = (reportLanguageSelect && reportLanguageSelect.value)
        || (window.NRI18n ? window.NRI18n.getLanguage() : "en");

      if (window.NRNativeBridge && window.NRNativeBridge.isAndroidNative()) {
        const nativePdf = await window.NRNativeBridge.generateBilateralPdfNative(payloadObj, lang);
        if (nativePdf && nativePdf.pdf_base64) {
          const bin = atob(nativePdf.pdf_base64);
          const arr = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i += 1) arr[i] = bin.charCodeAt(i);
          const blob = new Blob([arr], { type: "application/pdf" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `NetraRakshak_Bilateral_Report_${payloadObj.screening_id || "screening"}_${lang}.pdf`;
          document.body.appendChild(a);
          a.click();
          a.remove();
          URL.revokeObjectURL(url);
          return;
        }
      }

      const fd = new FormData();
      fd.append("language", lang);
      fd.append("bilateral_json", JSON.stringify(payloadObj));
      if (leftFileObj) fd.append("left_file", leftFileObj);
      if (rightFileObj) fd.append("right_file", rightFileObj);

      const response = await fetch("/api/report/bilateral-pdf", { method: "POST", body: fd });
      if (!response.ok) {
        let msg = t("errors.pdfFailed");
        try {
          const err = await response.json();
          if (err.detail) msg = tVal(err.detail);
        } catch (_) {}
        throw new Error(msg);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `NetraRakshak_Bilateral_Report_${payloadObj.screening_id || "screening"}_${lang}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      showError(tVal(err instanceof Error ? err.message : "") || t("errors.pdfFailed"));
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = origText;
      }
    }
  }

  downloadPdfBtn.addEventListener("click", async () => {
    const [lf, rf] = await Promise.all([prepareSubmissionFile("left"), prepareSubmissionFile("right")]);
    await downloadBilateralPdf(currentBilateral, lf, rf, downloadPdfBtn);
  });
  if (reportsExportActiveBtn) {
    reportsExportActiveBtn.addEventListener("click", async () => {
      const [lf, rf] = await Promise.all([prepareSubmissionFile("left"), prepareSubmissionFile("right")]);
      await downloadBilateralPdf(currentBilateral, lf, rf, reportsExportActiveBtn);
    });
  }

  async function viewStoredScreening(screeningId) {
    try {
      const res = await fetch(`/api/screenings/${encodeURIComponent(screeningId)}`);
      if (!res.ok) throw new Error(t("errors.loadScreening"));
      const data = await res.json();
      switchView("screening");
      renderBilateralResults(data);
    } catch (err) {
      showError(tVal(err instanceof Error ? err.message : "") || t("errors.loadScreening"));
    }
  }

  async function exportStoredScreeningPdf(screeningId, btn) {
    try {
      const res = await fetch(`/api/screenings/${encodeURIComponent(screeningId)}`);
      if (!res.ok) throw new Error(t("errors.loadScreening"));
      const data = await res.json();
      await downloadBilateralPdf(data, null, null, btn);
    } catch (err) {
      showError(tVal(err instanceof Error ? err.message : "") || t("errors.pdfFailed"));
    }
  }

  function populateHistoryRows(tbody, items, includeReportColOnly) {
    if (!tbody) return;
    tbody.innerHTML = "";
    if (!items || items.length === 0) {
      const tr = document.createElement("tr");
      const td = makeElem("td", "muted", t("history.noServerRecords"));
      td.colSpan = includeReportColOnly ? 7 : 8;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    items.forEach((item) => {
      const tr = document.createElement("tr");
      if (includeReportColOnly) {
        tr.appendChild(makeElem("td", null, item.screening_id));
        tr.appendChild(makeElem("td", null, item.record_id));
        tr.appendChild(makeElem("td", null, item.screening_date));
      } else {
        tr.appendChild(makeElem("td", null, item.record_id));
        tr.appendChild(makeElem("td", null, item.patient_name || "—"));
        tr.appendChild(makeElem("td", null, item.screening_date));
      }
      const tdL = document.createElement("td");
      tdL.appendChild(makeElem("span", `qa-badge ${badgeClassForText(item.left_outcome)}`, tVal(item.left_outcome)));
      const tdR = document.createElement("td");
      tdR.appendChild(makeElem("span", `qa-badge ${badgeClassForText(item.right_outcome)}`, tVal(item.right_outcome)));
      const tdQa = document.createElement("td");
      const lQa = item.left_qa_status || (item.left_status === "COMPLETED" ? "GOOD" : "NOT_PROVIDED");
      const rQa = item.right_qa_status || (item.right_status === "COMPLETED" ? "GOOD" : "NOT_PROVIDED");
      tdQa.appendChild(makeElem("span", `qa-badge ${badgeClassForText(lQa)}`, `OS: ${tVal(lQa)}`));
      tdQa.appendChild(document.createTextNode(" "));
      tdQa.appendChild(makeElem("span", `qa-badge ${badgeClassForText(rQa)}`, `OD: ${tVal(rQa)}`));

      tr.appendChild(tdL);
      tr.appendChild(tdR);
      tr.appendChild(tdQa);

      if (!includeReportColOnly) {
        const tdS = document.createElement("td");
        tdS.appendChild(makeElem("span", `qa-badge ${badgeClassForText(item.overall_status)}`, tVal(item.overall_status)));
        tr.appendChild(tdS);
      }

      const tdAct = document.createElement("td");
      const actWrap = makeElem("div", "result-actions");
      if (!includeReportColOnly) {
        const viewBtn = makeElem("button", "btn btn-secondary btn-sm", t("history.actionView"));
        viewBtn.type = "button";
        viewBtn.addEventListener("click", () => viewStoredScreening(item.screening_id));
        actWrap.appendChild(viewBtn);
      }
      const pdfBtn = makeElem("button", "btn btn-primary btn-sm", t("history.actionPdf"));
      pdfBtn.type = "button";
      pdfBtn.addEventListener("click", () => exportStoredScreeningPdf(item.screening_id, pdfBtn));
      actWrap.appendChild(pdfBtn);
      tdAct.appendChild(actWrap);
      tr.appendChild(tdAct);
      tbody.appendChild(tr);
    });
  }

  async function loadDashboard() {
    try {
      const res = await fetch("/api/dashboard/summary");
      if (!res.ok) return;
      const d = await res.json();
      document.getElementById("kpi-total-screenings").textContent = String(d.total_screenings || 0);
      document.getElementById("kpi-left-analyses").textContent = String(d.total_left_eye_analyses || 0);
      document.getElementById("kpi-right-analyses").textContent = String(d.total_right_eye_analyses || 0);
      document.getElementById("kpi-awaiting-review").textContent = String(d.screenings_awaiting_review || 0);
      document.getElementById("kpi-qa-warnings").textContent = String(d.image_quality_warnings || 0);
      const biEl = document.getElementById("kpi-bilateral-complete");
      const uniEl = document.getElementById("kpi-unilateral-count");
      const failEl = document.getElementById("kpi-partial-failures");
      if (biEl) biEl.textContent = String(d.bilateral_complete_count || 0);
      if (uniEl) uniEl.textContent = String(d.unilateral_count || 0);
      if (failEl) failEl.textContent = String(d.partial_failure_count || 0);

      const distWrap = document.getElementById("dash-distribution-bars");
      const distEmpty = document.getElementById("dash-dist-empty");
      const counts = d.prediction_distribution || {};
      const totalEyes = Object.values(counts).reduce((acc, v) => acc + Number(v || 0), 0);
      distWrap.innerHTML = "";
      if (totalEyes > 0) {
        distEmpty.hidden = true;
        getGradeNames().forEach((label, idx) => {
          const c = Number(counts[String(idx)] || 0);
          const pct = (c / totalEyes) * 100;
          const row = makeElem("div", "prob-row");
          row.appendChild(makeElem("span", "prob-label", label));
          const track = makeElem("div", "prob-track");
          const fill = makeElem("div", "prob-fill");
          fill.style.width = `${pct.toFixed(1)}%`;
          fill.style.backgroundColor = GRADE_COLORS[idx];
          track.appendChild(fill);
          row.appendChild(track);
          row.appendChild(makeElem("span", "prob-pct", `${c} (${pct.toFixed(0)}%)`));
          distWrap.appendChild(row);
        });
      } else {
        distEmpty.hidden = false;
      }

      const recent = d.recent_activity || [];

      const dashTbody = document.getElementById("dash-history-tbody");
      if (dashTbody) {
        dashTbody.innerHTML = "";
        if (recent.length === 0) {
          const tr = document.createElement("tr");
          const td = makeElem("td", "muted", t("dashboard.noRecentScreenings"));
          td.colSpan = 7;
          tr.appendChild(td);
          dashTbody.appendChild(tr);
        } else {
          recent.forEach((item) => {
            const tr = document.createElement("tr");
            tr.appendChild(makeElem("td", null, item.record_id));
            tr.appendChild(makeElem("td", null, item.screening_date));
            const tdL = document.createElement("td");
            tdL.appendChild(makeElem("span", `qa-badge ${badgeClassForText(item.left_outcome)}`, tVal(item.left_outcome)));
            const tdR = document.createElement("td");
            tdR.appendChild(makeElem("span", `qa-badge ${badgeClassForText(item.right_outcome)}`, tVal(item.right_outcome)));
            const tdQa = document.createElement("td");
            const lQa = item.left_qa_status || "—";
            const rQa = item.right_qa_status || "—";
            tdQa.appendChild(makeElem("span", `qa-badge ${badgeClassForText(lQa)}`, `OS: ${tVal(lQa)}`));
            tdQa.appendChild(document.createTextNode(" "));
            tdQa.appendChild(makeElem("span", `qa-badge ${badgeClassForText(rQa)}`, `OD: ${tVal(rQa)}`));
            const tdS = document.createElement("td");
            tdS.appendChild(makeElem("span", `qa-badge ${badgeClassForText(item.overall_status)}`, tVal(item.overall_status)));
            const tdAct = document.createElement("td");
            const b = makeElem("button", "btn btn-secondary btn-sm", t("history.actionView"));
            b.type = "button";
            b.addEventListener("click", () => viewStoredScreening(item.screening_id));
            tdAct.appendChild(b);
            tr.appendChild(tdL);
            tr.appendChild(tdR);
            tr.appendChild(tdQa);
            tr.appendChild(tdS);
            tr.appendChild(tdAct);
            dashTbody.appendChild(tr);
          });
        }
      }

      const camTbody = document.getElementById("dash-camera-stats-tbody");
      if (camTbody) {
        camTbody.innerHTML = "";
        const cams = d.camera_stats || [];
        if (cams.length === 0) {
          const tr = document.createElement("tr");
          const td = makeElem("td", "muted", t("dashboard.noCameraStats"));
          td.colSpan = 6;
          tr.appendChild(td);
          camTbody.appendChild(tr);
        } else {
          cams.forEach((c) => {
            const tr = document.createElement("tr");
            tr.appendChild(makeElem("td", null, tVal(c.camera_model)));
            tr.appendChild(makeElem("td", null, String(c.total_captured)));
            const tdG = document.createElement("td");
            tdG.appendChild(makeElem("span", "qa-badge qa-good", String(c.good_count)));
            const tdW = document.createElement("td");
            tdW.appendChild(makeElem("span", "qa-badge qa-warning", String(c.warning_count)));
            const tdU = document.createElement("td");
            tdU.appendChild(makeElem("span", c.unsuitable_count > 0 ? "qa-badge qa-unsuitable" : "qa-badge qa-neutral", String(c.unsuitable_count)));
            tr.appendChild(tdG);
            tr.appendChild(tdW);
            tr.appendChild(tdU);
            tr.appendChild(makeElem("td", null, `${Number(c.recapture_rate || 0).toFixed(1)}%`));
            camTbody.appendChild(tr);
          });
        }
      }
    } catch (_) {}
  }

  async function loadHistoryAndReports() {
    try {
      const params = new URLSearchParams();
      if (historySearchInput && historySearchInput.value.trim()) params.set("q", historySearchInput.value.trim());
      if (historyDateFrom && historyDateFrom.value) params.set("date_from", historyDateFrom.value);
      if (historyDateTo && historyDateTo.value) params.set("date_to", historyDateTo.value);
      if (historyStatusFilter && historyStatusFilter.value !== "all") params.set("status", historyStatusFilter.value);
      if (historyLeftFilter && historyLeftFilter.value !== "all") params.set("left_status", historyLeftFilter.value);
      if (historyRightFilter && historyRightFilter.value !== "all") params.set("right_status", historyRightFilter.value);

      const res = await fetch(`/api/screenings?${params.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      populateHistoryRows(historyTableBody, data.screenings || [], false);

      const allRes = params.toString() ? await fetch("/api/screenings") : null;
      const allData = allRes && allRes.ok ? await allRes.json() : data;
      populateHistoryRows(reportsTableBody, allData.screenings || [], true);
    } catch (_) {}
  }

  [historySearchInput, historyDateFrom, historyDateTo, historyStatusFilter, historyLeftFilter, historyRightFilter].forEach((el) => {
    if (el) el.addEventListener("input", loadHistoryAndReports);
  });
  if (historyRefreshBtn) historyRefreshBtn.addEventListener("click", loadHistoryAndReports);
  if (historyFilterClear) {
    historyFilterClear.addEventListener("click", () => {
      if (historySearchInput) historySearchInput.value = "";
      if (historyDateFrom) historyDateFrom.value = "";
      if (historyDateTo) historyDateTo.value = "";
      if (historyStatusFilter) historyStatusFilter.value = "all";
      if (historyLeftFilter) historyLeftFilter.value = "all";
      if (historyRightFilter) historyRightFilter.value = "all";
      loadHistoryAndReports();
    });
  }

  async function loadHealthSummary() {
    try {
      const healthRes = await fetch("/api/health");
      const h = await healthRes.json();
      if (h.model_loaded) {
        const dashCkpt = document.getElementById("dash-active-ckpt");
        if (dashCkpt) dashCkpt.textContent = `${h.architecture} (${h.active_checkpoint_key})`;
      }
    } catch (_) {
      // Health endpoint unavailable; dashboard metadata keeps static defaults
    }
  }

  // ---------------- OFFLINE STORAGE, SYNC ENGINE, VAULT & I18N WIRING ----------------
  function renderConnectivityIndicator(syncStateObj) {
    if (!connectivityPill || !connectivityText) return;
    const st = syncStateObj || (window.NRSyncManager
      ? window.NRSyncManager.getState()
      : { internetOnline: true, reachable: true, localEngineAvailable: true, syncState: "online", pendingCount: 0 });
    connectivityPill.classList.remove("sync-online", "sync-offline", "sync-syncing", "sync-synced", "sync-failed");
    if (connectivityRetryBtn) connectivityRetryBtn.hidden = true;
    const offlineBannerText = document.getElementById("offline-global-banner-text");

    if (st.syncState === "offline_ai_ready" || (!st.internetOnline && st.localEngineAvailable)) {
      connectivityPill.classList.add("sync-synced");
      connectivityText.textContent = t("connectivity.offlineAiReady");
      if (offlineGlobalBanner) offlineGlobalBanner.hidden = false;
      if (offlineBannerText) offlineBannerText.textContent = t("connectivity.offlineAiReadyDetails");
    } else if (!st.reachable && !st.localEngineAvailable) {
      connectivityPill.classList.add("sync-offline");
      connectivityText.textContent = t("connectivity.offline");
      if (offlineGlobalBanner) offlineGlobalBanner.hidden = false;
      if (offlineBannerText) offlineBannerText.textContent = t("connectivity.offlineBanner");
    } else if (st.syncState === "syncing") {
      connectivityPill.classList.add("sync-syncing");
      connectivityText.textContent = t("connectivity.syncing", { count: st.pendingCount || 1 });
      if (offlineGlobalBanner) offlineGlobalBanner.hidden = true;
    } else if (st.syncState === "failed") {
      connectivityPill.classList.add("sync-failed");
      connectivityText.textContent = t("connectivity.failed");
      if (connectivityRetryBtn) connectivityRetryBtn.hidden = false;
      if (offlineGlobalBanner) offlineGlobalBanner.hidden = true;
    } else if (st.syncState === "synced") {
      connectivityPill.classList.add("sync-synced");
      connectivityText.textContent = t("connectivity.synced");
      if (offlineGlobalBanner) offlineGlobalBanner.hidden = true;
    } else {
      connectivityPill.classList.add("sync-online");
      connectivityText.textContent = st.localEngineAvailable ? t("connectivity.onlineAiReady") : t("connectivity.online");
      if (offlineGlobalBanner) offlineGlobalBanner.hidden = true;
    }
    updateSubmitState();
  }

  function badgeClassForSyncStatus(syncStatus) {
    if (syncStatus === "FULLY_SYNCED" || syncStatus === "AI_ANALYSIS_COMPLETED") return "qa-good";
    if (syncStatus === "SYNC_FAILED" || syncStatus === "CONFLICT") return "qa-unsuitable";
    if (syncStatus === "DRAFT") return "qa-neutral";
    return "qa-warning";
  }

  function loadBlobIntoEyeSlot(side, fileObj) {
    if (!(fileObj instanceof Blob)) return;
    const prefix = side === "left" ? "left" : "right";
    const imgEl = document.getElementById(`${prefix}-image-preview`);
    const fileNameEl = document.getElementById(`${prefix}-file-name`);
    const fileInfoEl = document.getElementById(`${prefix}-file-info`);
    const dropPlaceholder = document.getElementById(`${prefix}-drop-placeholder`);
    const previewWrapper = document.getElementById(`${prefix}-preview-wrapper`);
    const viewerControls = document.getElementById(`${prefix}-viewer-controls`);
    const replaceBtn = document.getElementById(`${prefix}-replace-btn`);

    if (eyeState[side].objectUrl) URL.revokeObjectURL(eyeState[side].objectUrl);
    eyeState[side].file = fileObj;
    eyeState[side].objectUrl = URL.createObjectURL(fileObj);
    eyeState[side].zoom = 1;
    eyeState[side].rotation = 0;

    if (imgEl) {
      imgEl.src = eyeState[side].objectUrl;
      imgEl.style.transform = "scale(1) rotate(0deg)";
    }
    if (fileNameEl) fileNameEl.textContent = fileObj.name || `${side}_eye.png`;
    if (fileInfoEl) fileInfoEl.textContent = `${(fileObj.size / 1024).toFixed(1)} KB · IndexedDB Blob`;
    if (dropPlaceholder) dropPlaceholder.hidden = true;
    if (previewWrapper) previewWrapper.hidden = false;
    if (viewerControls) viewerControls.hidden = false;
    if (replaceBtn) replaceBtn.hidden = false;
  }

  async function openOfflineRecordInWorkspace(rec, editMode = false) {
    if (!rec) return;
    if (rec._locked) {
      switchView("history");
      if (vaultPassphraseInput) vaultPassphraseInput.focus();
      return;
    }

    if (rec.server_result && rec.server_screening_id && !editMode) {
      await viewStoredScreening(rec.server_screening_id);
      return;
    }

    resetScreeningWorkspace();
    switchView("screening");
    activeOfflineDraftId = rec.local_screening_id;

    const p = rec.patient_info || {};
    if (patientIdInput) patientIdInput.value = p.patient_id || "";
    if (patientNameInput) patientNameInput.value = p.patient_name || "";
    if (patientAgeInput) patientAgeInput.value = p.age || "";
    if (patientGenderInput) patientGenderInput.value = p.gender || "";
    if (screeningDateInput) screeningDateInput.value = p.screening_date || new Date().toISOString().slice(0, 10);
    if (cameraModelInput) cameraModelInput.value = p.camera_model || "";
    if (patientNotesInput) patientNotesInput.value = p.notes || "";
    if (patientConsentInput) patientConsentInput.checked = Boolean(rec.consent_given);

    if (rec.left_blob instanceof Blob) {
      loadBlobIntoEyeSlot("left", rec.left_blob);
      eyeState.left.qa = { status: "PENDING_OFFLINE", offline_pending: true, processable: true, summary_note: t("screening.qaOfflinePending") };
      renderQaAssistantPanel("left", "left");
    }
    if (rec.right_blob instanceof Blob) {
      loadBlobIntoEyeSlot("right", rec.right_blob);
      eyeState.right.qa = { status: "PENDING_OFFLINE", offline_pending: true, processable: true, summary_note: t("screening.qaOfflinePending") };
      renderQaAssistantPanel("right", "right");
    }

    if (offlineDraftNotice) {
      offlineDraftNotice.textContent = t("screening.offlinePendingBanner");
      offlineDraftNotice.hidden = false;
    }
    updateSubmitState();
    // If server is online now, run authentic technical QA on attached blobs
    const st = window.NRSyncManager ? window.NRSyncManager.getState() : { reachable: false };
    if (st.reachable) {
      if (eyeState.left.file) {
        const dtL = new DataTransfer();
        dtL.items.add(new File([eyeState.left.file], rec.left_meta?.name || "left.png", { type: eyeState.left.file.type || "image/png" }));
        document.getElementById("left-file-input").files = dtL.files;
        document.getElementById("left-file-input").dispatchEvent(new Event("change"));
      }
      if (eyeState.right.file) {
        const dtR = new DataTransfer();
        dtR.items.add(new File([eyeState.right.file], rec.right_meta?.name || "right.png", { type: eyeState.right.file.type || "image/png" }));
        document.getElementById("right-file-input").files = dtR.files;
        document.getElementById("right-file-input").dispatchEvent(new Event("change"));
      }
    }
  }

  async function refreshOfflineMetricsAndTable() {
    const db = window.NRIndexedDB;
    if (!db) return;

    const [metrics, records, vault, retDays] = await Promise.all([
      db.getQueueMetrics(),
      db.listOfflineScreenings(),
      db.getVaultStatus(),
      db.getRetentionDays(),
    ]);

    const setTxt = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = String(val);
    };
    setTxt("off-pending-total", metrics.pendingTotal);
    setTxt("off-awaiting-upload", metrics.awaitingUpload);
    setTxt("off-images-awaiting", metrics.imagesAwaiting);
    setTxt("off-awaiting-ai", metrics.awaitingAi);
    setTxt("off-synced-count", metrics.syncedCount);
    setTxt("off-failed-count", metrics.failedCount);

    const lastSyncEl = document.getElementById("off-last-sync");
    if (lastSyncEl) {
      const fmt = metrics.lastSyncAt ? new Date(metrics.lastSyncAt).toLocaleString() : t("dashboard.neverSynced");
      lastSyncEl.textContent = `${t("dashboard.lastSyncPrefix")} ${fmt}`;
    }

    if (retentionDaysInput && document.activeElement !== retentionDaysInput) {
      retentionDaysInput.value = String(retDays);
    }

    if (vaultStatusBadge) {
      vaultStatusBadge.className = "chip";
      if (!vault.enabled) {
        vaultStatusBadge.textContent = t("history.encryptionStatusOff");
        if (vaultDisableBtn) vaultDisableBtn.hidden = true;
      } else if (vault.unlocked) {
        vaultStatusBadge.textContent = t("history.encryptionStatusOn");
        vaultStatusBadge.className = "qa-badge qa-good";
        if (vaultDisableBtn) vaultDisableBtn.hidden = false;
      } else {
        vaultStatusBadge.textContent = t("history.encryptionStatusLocked");
        vaultStatusBadge.className = "qa-badge qa-warning";
        if (vaultDisableBtn) vaultDisableBtn.hidden = true;
      }
    }

    if (offlineHistoryTbody) {
      offlineHistoryTbody.innerHTML = "";
      if (records.length === 0) {
        const tr = document.createElement("tr");
        const td = makeElem("td", "muted", t("history.noOfflineRecords"));
        td.colSpan = 7;
        tr.appendChild(td);
        offlineHistoryTbody.appendChild(tr);
      } else {
        records.forEach((rec) => {
          const tr = document.createElement("tr");
          const p = rec.patient_info || {};
          const eyesDesc = [
            rec.left_meta ? `OS${rec.left_synced ? " ✓" : ""}` : null,
            rec.right_meta ? `OD${rec.right_synced ? " ✓" : ""}` : null,
          ].filter(Boolean).join(" · ") || tVal("Not Provided");

          tr.appendChild(makeElem("td", null, rec.local_screening_id.slice(0, 14)));
          tr.appendChild(makeElem("td", null, `${p.patient_id || "—"} ${p.patient_name ? `(${p.patient_name})` : ""}`));
          tr.appendChild(makeElem("td", null, eyesDesc));

          const tdSync = document.createElement("td");
          const syncLbl = t(`history.status.${rec.sync_status}`);
          tdSync.appendChild(makeElem("span", `qa-badge ${badgeClassForSyncStatus(rec.sync_status)}`, syncLbl));
          tr.appendChild(tdSync);

          const tdAi = document.createElement("td");
          const aiLbl = rec.ai_status === "COMPLETED"
            ? t("history.status.AI_ANALYSIS_COMPLETED")
            : rec.ai_status === "PARTIALLY_COMPLETED"
              ? t("history.status.PARTIALLY_COMPLETED")
              : t("history.status.PENDING_AI_ANALYSIS");
          tdAi.appendChild(makeElem("span", `qa-badge ${badgeClassForSyncStatus(rec.ai_status)}`, aiLbl));
          tr.appendChild(tdAi);

          tr.appendChild(makeElem("td", null, rec.updated_at_utc ? rec.updated_at_utc.slice(0, 16).replace("T", " ") : "—"));

          const tdAct = document.createElement("td");
          const actWrap = makeElem("div", "table-actions");

          const openBtn = makeElem("button", "btn btn-secondary btn-xs", t("history.actionOpen"));
          openBtn.type = "button";
          openBtn.addEventListener("click", () => openOfflineRecordInWorkspace(rec, false));
          actWrap.appendChild(openBtn);

          if (rec.sync_status !== "FULLY_SYNCED" && !rec._locked) {
            const editBtn = makeElem("button", "btn btn-secondary btn-xs", t("history.actionEditDraft"));
            editBtn.type = "button";
            editBtn.addEventListener("click", () => openOfflineRecordInWorkspace(rec, true));
            actWrap.appendChild(editBtn);

            const retryBtn = makeElem("button", "btn btn-primary btn-xs", t("history.actionRetrySync"));
            retryBtn.type = "button";
            retryBtn.addEventListener("click", async () => {
              if (rec.sync_status === "CONFLICT") {
                const srvVer = rec.conflict_server_record?.server_version || "?";
                const overwrite = window.confirm(t("history.conflictPrompt", { id: rec.local_screening_id, version: srvVer }));
                if (overwrite) {
                  await window.NRSyncManager.syncPendingScreenings({ manual: true, onlyLocalId: rec.local_screening_id, forceOverwrite: true });
                } else {
                  const srvRec = rec.conflict_server_record?.record;
                  if (srvRec) {
                    await db.patchOfflineScreening(rec.local_screening_id, (r) => ({
                      ...r,
                      sync_status: "FULLY_SYNCED",
                      server_screening_id: srvRec.screening_id,
                      server_version: srvRec.server_version,
                      patient_info: srvRec.patient_info || r.patient_info,
                      server_result: srvRec,
                      conflict_server_record: null,
                      last_error: "",
                    }));
                  }
                }
              } else {
                await window.NRSyncManager.syncPendingScreenings({ manual: true, onlyLocalId: rec.local_screening_id });
              }
              await refreshOfflineMetricsAndTable();
              await loadDashboard();
              await loadHistoryAndReports();
            });
            actWrap.appendChild(retryBtn);
          }

          if (rec.last_error) {
            const errBtn = makeElem("button", "btn btn-secondary btn-xs", t("history.actionViewError"));
            errBtn.type = "button";
            errBtn.addEventListener("click", () => window.alert(rec.last_error));
            actWrap.appendChild(errBtn);
          }

          const delBtn = makeElem("button", "btn btn-secondary btn-xs", t("history.actionDelete"));
          delBtn.type = "button";
          delBtn.addEventListener("click", async () => {
            const msg = rec.sync_status === "FULLY_SYNCED"
              ? t("history.confirmDeleteSynced")
              : t("history.confirmDeletePending");
            if (!window.confirm(msg)) return;
            await db.deleteOfflineScreening(rec.local_screening_id);
            await refreshOfflineMetricsAndTable();
          });
          actWrap.appendChild(delBtn);

          tdAct.appendChild(actWrap);
          tr.appendChild(tdAct);
          offlineHistoryTbody.appendChild(tr);
        });
      }
    }
  }

  if (saveOfflineBtn) {
    saveOfflineBtn.addEventListener("click", async () => {
      clearError();
      if (patientConsentInput && !patientConsentInput.checked) {
        showError(t("screening.consentRequired"));
        patientConsentInput.focus();
        return;
      }
      if (!eyeState.left.file && !eyeState.right.file) {
        showError(t("screening.submitDefault"));
        return;
      }
      saveOfflineBtn.disabled = true;
      try {
        const [lf, rf] = await Promise.all([prepareSubmissionFile("left"), prepareSubmissionFile("right")]);
        const saved = await window.NRIndexedDB.saveOfflineScreening({
          local_screening_id: activeOfflineDraftId,
          consent_given: Boolean(patientConsentInput && patientConsentInput.checked),
          patient_info: {
            patient_id: patientIdInput ? patientIdInput.value : "",
            patient_name: patientNameInput ? patientNameInput.value : "",
            age: patientAgeInput ? patientAgeInput.value : "",
            gender: patientGenderInput ? patientGenderInput.value : "",
            screening_date: screeningDateInput ? screeningDateInput.value : "",
            camera_model: cameraModelInput ? cameraModelInput.value : "",
            notes: patientNotesInput ? patientNotesInput.value : "",
          },
          left_file: lf,
          right_file: rf,
          sync_status: "PENDING_SYNC",
        });
        activeOfflineDraftId = saved.local_screening_id;
        if (offlineDraftNotice) {
          offlineDraftNotice.textContent = `${t("screening.saveOfflineDone", { id: saved.local_screening_id })} ${t("screening.offlinePendingBanner")}`;
          offlineDraftNotice.hidden = false;
        }
        await refreshOfflineMetricsAndTable();
        if (window.NRSyncManager) {
          await window.NRSyncManager.registerBackgroundSync();
          if (window.NRSyncManager.getState().reachable) {
            await window.NRSyncManager.syncPendingScreenings({ manual: true, onlyLocalId: saved.local_screening_id });
            await loadDashboard();
            await loadHistoryAndReports();
          }
        }
      } catch (err) {
        showError(tVal(err instanceof Error ? err.message : "") || t("errors.saveOfflineFailed"));
      } finally {
        updateSubmitState();
      }
    });
  }

  [dashSyncNowBtn, historySyncNowBtn, connectivityRetryBtn].forEach((btn) => {
    if (!btn || !window.NRSyncManager) return;
    btn.addEventListener("click", async () => {
      await window.NRSyncManager.syncPendingScreenings({ manual: true });
      await refreshOfflineMetricsAndTable();
      await loadDashboard();
      await loadHistoryAndReports();
    });
  });

  if (retentionDaysInput && window.NRIndexedDB) {
    retentionDaysInput.addEventListener("change", async () => {
      await window.NRIndexedDB.setRetentionDays(retentionDaysInput.value);
    });
  }
  if (pruneSyncedBtn && window.NRIndexedDB) {
    pruneSyncedBtn.addEventListener("click", async () => {
      await window.NRIndexedDB.pruneSyncedRecords(0);
      await refreshOfflineMetricsAndTable();
    });
  }

  if (vaultUnlockBtn && window.NRIndexedDB) {
    vaultUnlockBtn.addEventListener("click", async () => {
      const pass = vaultPassphraseInput ? vaultPassphraseInput.value : "";
      try {
        const status = await window.NRIndexedDB.getVaultStatus();
        if (!status.enabled) {
          await window.NRIndexedDB.enableVaultPassphrase(pass);
        } else {
          await window.NRIndexedDB.unlockVault(pass);
        }
        if (vaultPassphraseInput) vaultPassphraseInput.value = "";
        await refreshOfflineMetricsAndTable();
      } catch (err) {
        window.alert(tVal(err instanceof Error ? err.message : "") || t("errors.vaultFailed"));
      }
    });
  }

  if (vaultDisableBtn && window.NRIndexedDB) {
    vaultDisableBtn.addEventListener("click", async () => {
      try {
        await window.NRIndexedDB.disableVaultPassphrase();
        await refreshOfflineMetricsAndTable();
      } catch (err) {
        window.alert(tVal(err instanceof Error ? err.message : "") || t("errors.vaultDisableFailed"));
      }
    });
  }

  // PWA Install Prompt
  let deferredInstallPrompt = null;
  window.addEventListener("beforeinstallprompt", (ev) => {
    ev.preventDefault();
    deferredInstallPrompt = ev;
    if (pwaInstallBtn) pwaInstallBtn.hidden = false;
  });
  if (pwaInstallBtn) {
    pwaInstallBtn.addEventListener("click", async () => {
      if (!deferredInstallPrompt) return;
      deferredInstallPrompt.prompt();
      await deferredInstallPrompt.userChoice;
      deferredInstallPrompt = null;
      pwaInstallBtn.hidden = true;
    });
  }

  // Bootstrap i18n, Sync Manager, and Initial Workspace State
  async function bootstrapApp() {
    if (window.NRI18n) {
      const activeLang = await window.NRI18n.initI18n();
      if (reportLanguageSelect) reportLanguageSelect.value = activeLang;
      window.NRI18n.onLanguageChange((newLang) => {
        if (reportLanguageSelect) reportLanguageSelect.value = newLang;
        if (topbarTitle) {
          const titleKey = `app.viewTitle.${currentViewName}`;
          const loc = t(titleKey);
          if (loc !== titleKey) topbarTitle.textContent = loc;
        }
        renderConnectivityIndicator();
        renderQaAssistantPanel("left", "left");
        renderQaAssistantPanel("right", "right");
        updateSubmitState();
        refreshOfflineMetricsAndTable();
        loadDashboard();
        loadHistoryAndReports();
        if (currentBilateral) renderBilateralResults(currentBilateral);
      });
    }

    if (window.NRSyncManager) {
      window.NRSyncManager.onUpdate(async (st) => {
        renderConnectivityIndicator(st);
        await refreshOfflineMetricsAndTable();
      });
      await window.NRSyncManager.init();
    }

    updateSubmitState();
    await loadHealthSummary();
    await refreshOfflineMetricsAndTable();
    await loadDashboard();
  }

  bootstrapApp();
})();
