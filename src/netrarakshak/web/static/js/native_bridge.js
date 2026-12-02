(() => {
  function getAndroidPlugin() {
    if (window.Capacitor && window.Capacitor.Plugins && window.Capacitor.Plugins.NetraRakshakOffline) {
      return window.Capacitor.Plugins.NetraRakshakOffline;
    }
    return null;
  }

  function isAndroidNative() {
    return Boolean(getAndroidPlugin());
  }

  async function fileToBase64(file) {
    const ab = await file.arrayBuffer();
    const bytes = new Uint8Array(ab);
    let binary = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }

  async function getLocalEngineStatus() {
    const native = getAndroidPlugin();
    if (native && typeof native.getRuntimeStatus === "function") {
      try {
        const res = await native.getRuntimeStatus();
        return {
          platform: "android",
          runtimeEnvironment: "Android Local",
          serviceRunning: true,
          modelLoaded: Boolean(res.model_loaded),
          manifestValid: Boolean(res.manifest_valid),
          gradcamAvailable: Boolean(res.gradcam_available),
          modelVersion: res.model_version || "aptos2019-efficientnet_b0-onnx",
          loadError: res.load_error || null,
        };
      } catch (err) {
        return {
          platform: "android",
          runtimeEnvironment: "Android Local",
          serviceRunning: false,
          modelLoaded: false,
          manifestValid: false,
          gradcamAvailable: false,
          loadError: err?.message || "Android native inference plugin error",
        };
      }
    }

    // Windows / Desktop Local FastAPI PyTorch Backend Check (works with zero internet access on 127.0.0.1)
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    try {
      const res = await fetch("/api/health", { cache: "no-store", signal: controller.signal });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const h = await res.json();
      return {
        platform: "windows",
        runtimeEnvironment: h.runtime_environment || "Windows Local",
        serviceRunning: Boolean(h.service_running !== false),
        modelLoaded: Boolean(h.model_loaded),
        manifestValid: Boolean(h.manifest_valid !== false),
        gradcamAvailable: Boolean(h.gradcam_available ?? h.model_loaded),
        inferenceInProgress: Boolean(h.inference_in_progress),
        modelVersion: `${h.architecture || "efficientnet_b0"}-${h.active_checkpoint_key || "baseline"}-ep${h.checkpoint_epoch ?? ""}`,
        loadError: h.load_error || null,
        rawHealth: h,
      };
    } catch (_) {
      clearTimeout(timer);
      return {
        platform: "web",
        runtimeEnvironment: "Unavailable",
        serviceRunning: false,
        modelLoaded: false,
        manifestValid: false,
        gradcamAvailable: false,
        loadError: "Local AI service unreachable.",
      };
    }
  }

  async function assessQualityNative(file, side, cameraModel) {
    const native = getAndroidPlugin();
    if (!native || typeof native.assessQuality !== "function") return null;
    const b64 = await fileToBase64(file);
    return native.assessQuality({
      eye: side === "left" ? "OS" : "OD",
      filename: file.name || `${side}.png`,
      camera_model: cameraModel || "",
      image_base64: b64,
    });
  }

  async function predictBilateralNative({ leftFile, rightFile, patientInfo, localScreeningId }) {
    const native = getAndroidPlugin();
    if (!native || typeof native.predictBilateral !== "function") {
      throw new Error("Android native AI inference plugin is not loaded.");
    }
    const payload = {
      local_screening_id: localScreeningId || "",
      patient_info: patientInfo || {},
      left_image_base64: leftFile ? await fileToBase64(leftFile) : null,
      left_filename: leftFile ? (leftFile.name || "left.png") : null,
      right_image_base64: rightFile ? await fileToBase64(rightFile) : null,
      right_filename: rightFile ? (rightFile.name || "right.png") : null,
    };
    return native.predictBilateral(payload);
  }

  async function generateBilateralPdfNative(bilateralResult, language = "en") {
    const native = getAndroidPlugin();
    if (!native || typeof native.generateBilateralPdf !== "function") return null;
    return native.generateBilateralPdf({
      bilateral_json: JSON.stringify(bilateralResult),
      language: language === "kn" ? "kn" : "en",
    });
  }

  window.NRNativeBridge = {
    isAndroidNative,
    getLocalEngineStatus,
    assessQualityNative,
    predictBilateralNative,
    generateBilateralPdfNative,
  };
})();
