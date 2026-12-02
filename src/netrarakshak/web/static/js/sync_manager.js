(() => {
  const listeners = new Set();
  const state = {
    internetOnline: navigator.onLine !== false,
    reachable: navigator.onLine !== false,
    localEngineAvailable: false,
    modelLoaded: false,
    gradcamAvailable: false,
    manifestValid: false,
    runtimeEnvironment: "Unknown",
    syncState: navigator.onLine !== false ? "online" : "offline", // online | offline | offline_ai_ready | syncing | synced | failed
    pendingCount: 0,
    lastError: "",
    lastCheckAt: null,
  };

  let syncMutex = false;
  let retryTimer = null;

  function emit() {
    listeners.forEach((cb) => {
      try {
        cb({ ...state });
      } catch (_) {}
    });
    window.dispatchEvent(new CustomEvent("netrarakshak:syncupdate", { detail: { ...state } }));
  }

  function onUpdate(cb) {
    if (typeof cb === "function") listeners.add(cb);
    return () => listeners.delete(cb);
  }

  async function checkReachability() {
    state.internetOnline = navigator.onLine !== false;
    const bridge = window.NRNativeBridge;
    const eng = bridge
      ? await bridge.getLocalEngineStatus()
      : { serviceRunning: false, modelLoaded: false, manifestValid: false, gradcamAvailable: false, runtimeEnvironment: "Unavailable" };

    state.localEngineAvailable = Boolean(eng.serviceRunning && eng.modelLoaded);
    state.modelLoaded = Boolean(eng.modelLoaded);
    state.manifestValid = Boolean(eng.manifestValid);
    state.gradcamAvailable = Boolean(eng.gradcamAvailable);
    state.runtimeEnvironment = eng.runtimeEnvironment || "Unknown";

    // On Windows laptop offline mode, localhost FastAPI service is reachable on 127.0.0.1 even when internet is offline.
    let backendReachable = eng.platform === "windows" && eng.serviceRunning;
    if (!backendReachable && state.internetOnline) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 3000);
      try {
        const res = await fetch("/api/health", { cache: "no-store", signal: controller.signal });
        clearTimeout(timer);
        if (res.ok) backendReachable = true;
      } catch (_) {
        clearTimeout(timer);
      }
    }

    state.reachable = Boolean(backendReachable);
    if (!state.internetOnline && state.localEngineAvailable) {
      state.syncState = "offline_ai_ready";
    } else if (!state.reachable && !state.localEngineAvailable) {
      state.syncState = "offline";
    } else if (state.syncState === "offline" || state.syncState === "offline_ai_ready") {
      state.syncState = "online";
    }
    state.lastCheckAt = new Date().toISOString();
    emit();
    return state.reachable;
  }

  async function registerBackgroundSync() {
    if ("serviceWorker" in navigator) {
      try {
        const reg = await navigator.serviceWorker.ready;
        if (reg && "sync" in reg) {
          await reg.sync.register("netrarakshak-sync-screenings");
        }
      } catch (_) {
        // Background Sync API unavailable in this browser; foreground listeners handle sync reliably
      }
    }
  }

  function scheduleBackoffRetry(delayMs) {
    if (retryTimer) clearTimeout(retryTimer);
    retryTimer = setTimeout(() => {
      syncPendingScreenings();
    }, Math.max(3000, Math.min(delayMs, 300000)));
  }

  async function syncOneRecord(localId, options = {}) {
    const db = window.NRIndexedDB;
    if (!db) return null;
    const rec = await db.getScreening(localId);
    if (!rec || rec._locked) return null;

    await db.patchOfflineScreening(localId, (r) => ({ ...r, sync_status: "SYNCING", last_error: "" }));

    // 1. Metadata upsert + conflict check (also preserves pre-computed offline AI results without overwriting)
    const upsertPayload = {
      local_screening_id: rec.local_screening_id,
      idempotency_key: rec.idempotency_key,
      client_updated_at: rec.updated_at_utc,
      expected_server_version: options.forceOverwrite ? null : rec.server_version,
      force_overwrite: Boolean(options.forceOverwrite),
      consent_given: rec.consent_given,
      created_at_utc: rec.created_at_utc,
      patient_info: rec.patient_info,
    };
    if (rec.server_result && rec.ai_status === "COMPLETED") {
      upsertPayload.offline_ai_result = rec.server_result;
    }

    const upsertRes = await fetch("/api/sync/screenings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(upsertPayload),
    });
    const upsertBody = await upsertRes.json();
    if (upsertRes.status === 409 && upsertBody.conflict) {
      return db.patchOfflineScreening(localId, (r) => ({
        ...r,
        sync_status: "CONFLICT",
        last_error: `Server conflict (v${upsertBody.server_version}).`,
        conflict_server_record: upsertBody,
      }));
    }
    if (!upsertRes.ok) {
      throw new Error(upsertBody.detail || `Metadata sync failed (${upsertRes.status})`);
    }

    await db.patchOfflineScreening(localId, (r) => ({
      ...r,
      server_screening_id: upsertBody.screening_id,
      server_version: upsertBody.server_version,
    }));

    // If offline AI result was already computed locally and persisted on server, mark synced without re-running
    if (upsertBody.sync_state === "FULLY_SYNCED" && rec.server_result) {
      return db.patchOfflineScreening(localId, (r) => ({
        ...r,
        sync_status: "FULLY_SYNCED",
        left_synced: Boolean(r.left_meta),
        right_synced: Boolean(r.right_meta),
        synced_at_utc: new Date().toISOString(),
        last_error: "",
        left_blob: null,
        right_blob: null,
      }));
    }

    // 2. Upload each eye blob independently if present & not yet synced
    let anyEyeError = "";
    const eyes = [
      { code: "OS", blobKey: "left_blob", syncedKey: "left_synced", idempKey: "left_idempotency_key", metaKey: "left_meta" },
      { code: "OD", blobKey: "right_blob", syncedKey: "right_synced", idempKey: "right_idempotency_key", metaKey: "right_meta" },
    ];

    let pendingAiOnly = false;
    for (const eye of eyes) {
      const current = await db.getScreening(localId);
      if (!current[eye.metaKey]) continue;
      if (current[eye.syncedKey]) continue;
      if (!(current[eye.blobKey] instanceof Blob)) {
        anyEyeError = `Missing local blob for ${eye.code}; please re-attach image.`;
        continue;
      }

      const fd = new FormData();
      fd.append("eye", eye.code);
      fd.append("file", current[eye.blobKey], current[eye.metaKey].name || `${eye.code}.png`);
      fd.append("eye_idempotency_key", current[eye.idempKey] || `${eye.code}-${localId}`);

      const eyeRes = await fetch(`/api/sync/screenings/${encodeURIComponent(localId)}/eye`, {
        method: "POST",
        body: fd,
      });
      const eyeBody = await eyeRes.json();
      if (eyeRes.status === 503) {
        pendingAiOnly = true;
        anyEyeError = eyeBody.detail || "Model not loaded on server yet.";
        continue;
      }
      if (!eyeRes.ok) {
        anyEyeError = eyeBody.detail || `Failed to upload ${eye.code} (${eyeRes.status})`;
        continue;
      }

      const eyePayload = eyeBody.eye || {};
      const eyeFailed = eyePayload.status === "FAILED";
      await db.patchOfflineScreening(localId, (r) => ({
        ...r,
        [eye.syncedKey]: true,
        server_version: eyeBody.server_version ?? r.server_version,
        last_error: eyeFailed ? `${eye.code}: ${eyePayload.error || "Quality/analysis rejected"}` : r.last_error,
      }));
    }

    // 3. Finalize sync state
    const afterEyes = await db.getScreening(localId);
    const finRes = await fetch(`/api/sync/screenings/${encodeURIComponent(localId)}/finalize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        left_expected: Boolean(afterEyes.left_meta),
        right_expected: Boolean(afterEyes.right_meta),
      }),
    });
    const finBody = await finRes.json();
    if (!finRes.ok) {
      throw new Error(finBody.detail || `Finalize sync failed (${finRes.status})`);
    }

    const finalSyncState = pendingAiOnly ? "PENDING_AI_ANALYSIS" : (finBody.sync_state || "FULLY_SYNCED");
    const isFullyDone = finalSyncState === "FULLY_SYNCED";

    return db.patchOfflineScreening(localId, (r) => ({
      ...r,
      sync_status: finalSyncState,
      ai_status: pendingAiOnly
        ? "PENDING_AI_ANALYSIS"
        : isFullyDone
          ? "COMPLETED"
          : finalSyncState === "PARTIALLY_COMPLETED"
            ? "PARTIALLY_COMPLETED"
            : "FAILED",
      server_screening_id: finBody.screening_id || r.server_screening_id,
      server_version: finBody.server_version ?? r.server_version,
      synced_at_utc: finBody.synced_at_utc || new Date().toISOString(),
      last_error: anyEyeError || r.last_error || "",
      server_result: finBody.record || r.server_result,
      // Minimize retained retinal binaries once confirmed uploaded & analyzed
      left_blob: isFullyDone ? null : r.left_blob,
      right_blob: isFullyDone ? null : r.right_blob,
      retry_count: 0,
      next_retry_at: null,
    }));
  }

  async function syncPendingScreenings({ manual = false, onlyLocalId = null, forceOverwrite = false } = {}) {
    const db = window.NRIndexedDB;
    if (!db || syncMutex) return { skipped: true };

    const isReachable = await checkReachability();
    const metricsBefore = await db.getQueueMetrics();
    state.pendingCount = metricsBefore.pendingTotal;

    if (!isReachable) {
      await registerBackgroundSync();
      emit();
      return { offline: true, synced: 0, failed: 0 };
    }

    const all = await db.listOfflineScreenings();
    const now = Date.now();
    const eligible = all.filter((r) => {
      if (onlyLocalId) return r.local_screening_id === onlyLocalId;
      if (r._locked) return false;
      if (!["SAVED_OFFLINE", "PENDING_SYNC", "PENDING_AI_ANALYSIS", "OFFLINE_AI_COMPLETED", "SYNC_FAILED", "PARTIALLY_COMPLETED"].includes(r.sync_status)) {
        return false;
      }
      if (!manual && r.next_retry_at && Date.parse(r.next_retry_at) > now) return false;
      return true;
    });

    if (eligible.length === 0) {
      state.syncState = metricsBefore.failedCount > 0 ? "failed" : metricsBefore.syncedCount > 0 ? "synced" : "online";
      emit();
      return { synced: 0, failed: metricsBefore.failedCount };
    }

    syncMutex = true;
    state.syncState = "syncing";
    state.pendingCount = eligible.length;
    state.lastError = "";
    emit();

    let synced = 0;
    let failed = 0;
    let maxRetryCount = 0;

    try {
      for (const item of eligible) {
        try {
          const updated = await syncOneRecord(item.local_screening_id, { forceOverwrite });
          if (updated && ["FULLY_SYNCED", "AI_ANALYSIS_COMPLETED"].includes(updated.sync_status)) {
            synced += 1;
          } else if (updated && updated.sync_status === "CONFLICT") {
            failed += 1;
          }
        } catch (err) {
          failed += 1;
          const retries = Number(item.retry_count || 0) + 1;
          maxRetryCount = Math.max(maxRetryCount, retries);
          const delayMs = Math.min(300000, 3000 * Math.pow(2, Math.min(retries, 6)));
          state.lastError = err instanceof Error ? err.message : "Synchronisation failed";
          await db.patchOfflineScreening(item.local_screening_id, (r) => ({
            ...r,
            sync_status: "SYNC_FAILED",
            retry_count: retries,
            next_retry_at: new Date(Date.now() + delayMs).toISOString(),
            last_error: state.lastError,
          }));
        }
      }
      await db.setLastSyncAt(new Date().toISOString());
      await db.pruneSyncedRecords();
    } finally {
      syncMutex = false;
    }

    const metricsAfter = await db.getQueueMetrics();
    state.pendingCount = metricsAfter.pendingTotal;
    if (failed > 0 || metricsAfter.failedCount > 0) {
      state.syncState = "failed";
      if (maxRetryCount > 0) {
        scheduleBackoffRetry(Math.min(300000, 3000 * Math.pow(2, Math.min(maxRetryCount, 6))));
      }
    } else if (synced > 0 || metricsAfter.syncedCount > 0) {
      state.syncState = "synced";
    } else {
      state.syncState = "online";
    }
    emit();
    return { synced, failed };
  }

  async function init() {
    if ("serviceWorker" in navigator) {
      try {
        await navigator.serviceWorker.register("/sw.js", { scope: "/" });
        navigator.serviceWorker.addEventListener("message", (ev) => {
          if (ev.data && ev.data.type === "TRIGGER_SCREENING_SYNC") {
            syncPendingScreenings({ manual: true });
          }
        });
      } catch (_) {}
    }

    window.addEventListener("online", () => syncPendingScreenings({ manual: true }));
    window.addEventListener("offline", () => {
      state.reachable = false;
      state.syncState = "offline";
      emit();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") checkReachability();
    });

    await checkReachability();
    if (state.reachable) {
      await syncPendingScreenings({ manual: false });
    }
  }

  window.NRSyncManager = {
    init,
    getState: () => ({ ...state }),
    checkReachability,
    syncPendingScreenings,
    registerBackgroundSync,
    onUpdate,
  };
})();
