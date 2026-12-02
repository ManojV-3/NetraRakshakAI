(() => {
  const DB_NAME = "netrarakshak_offline_v1";
  const DB_VERSION = 1;
  const STORE_SCREENINGS = "screenings";
  const STORE_SETTINGS = "settings";
  const DEFAULT_RETENTION_DAYS = 14;
  const ENC_CHECK_PLAINTEXT = "NETRARAKSHAK_VAULT_OK_V1";

  let sessionKey = null; // In-memory Web Crypto CryptoKey only; never hardcoded or written to disk

  function generateUuid() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    const rnd = () => Math.floor((1 + Math.random()) * 0x10000).toString(16).slice(1);
    return `${rnd()}${rnd()}-${rnd()}-4${rnd().slice(1)}-${rnd()}-${rnd()}${rnd()}${rnd()}`;
  }

  function openDb() {
    return new Promise((resolve, reject) => {
      if (!window.indexedDB) {
        reject(new Error("IndexedDB is not supported in this browser."));
        return;
      }
      const req = window.indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = (ev) => {
        const db = ev.target.result;
        if (!db.objectStoreNames.contains(STORE_SCREENINGS)) {
          const store = db.createObjectStore(STORE_SCREENINGS, { keyPath: "local_screening_id" });
          store.createIndex("sync_status", "sync_status", { unique: false });
          store.createIndex("updated_at_utc", "updated_at_utc", { unique: false });
        }
        if (!db.objectStoreNames.contains(STORE_SETTINGS)) {
          db.createObjectStore(STORE_SETTINGS, { keyPath: "key" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB."));
    });
  }

  async function idbGet(storeName, key) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readonly");
      const req = tx.objectStore(storeName).get(key);
      req.onsuccess = () => resolve(req.result ?? null);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  }

  async function idbPut(storeName, value) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readwrite");
      const req = tx.objectStore(storeName).put(value);
      req.onsuccess = () => resolve(value);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  }

  async function idbDelete(storeName, key) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readwrite");
      const req = tx.objectStore(storeName).delete(key);
      req.onsuccess = () => resolve(true);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  }

  async function idbGetAll(storeName) {
    const db = await openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readonly");
      const req = tx.objectStore(storeName).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  }

  async function deriveAesKey(passphrase, saltBytes) {
    const enc = new TextEncoder();
    const baseKey = await window.crypto.subtle.importKey(
      "raw",
      enc.encode(passphrase),
      "PBKDF2",
      false,
      ["deriveKey"]
    );
    return window.crypto.subtle.deriveKey(
      { name: "PBKDF2", salt: saltBytes, iterations: 120000, hash: "SHA-256" },
      baseKey,
      { name: "AES-GCM", length: 256 },
      false,
      ["encrypt", "decrypt"]
    );
  }

  async function encryptBytes(key, rawBytes) {
    const iv = window.crypto.getRandomValues(new Uint8Array(12));
    const cipherBuf = await window.crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, rawBytes);
    return { iv: Array.from(iv), data: cipherBuf };
  }

  async function decryptBytes(key, envelope) {
    const iv = new Uint8Array(envelope.iv);
    return window.crypto.subtle.decrypt({ name: "AES-GCM", iv }, key, envelope.data);
  }

  async function encryptJson(key, obj) {
    const raw = new TextEncoder().encode(JSON.stringify(obj));
    return encryptBytes(key, raw);
  }

  async function decryptJson(key, envelope) {
    const buf = await decryptBytes(key, envelope);
    return JSON.parse(new TextDecoder().decode(buf));
  }

  async function getVaultStatus() {
    const meta = await idbGet(STORE_SETTINGS, "vault_meta");
    if (!meta || !meta.enabled) {
      return { enabled: false, unlocked: true, hasCrypto: Boolean(window.crypto && window.crypto.subtle) };
    }
    return {
      enabled: true,
      unlocked: Boolean(sessionKey),
      hasCrypto: Boolean(window.crypto && window.crypto.subtle),
    };
  }

  async function enableVaultPassphrase(passphrase) {
    if (!window.crypto || !window.crypto.subtle) {
      throw new Error("Web Crypto API is unavailable in this context.");
    }
    const clean = String(passphrase || "");
    if (clean.length < 6) throw new Error("Passphrase must be at least 6 characters.");

    const existing = await idbGetAll(STORE_SCREENINGS);
    const decryptedRecords = [];
    for (const r of existing) {
      decryptedRecords.push(await decodeRecord(r));
    }

    const salt = window.crypto.getRandomValues(new Uint8Array(16));
    const newKey = await deriveAesKey(clean, salt);
    const verifyEnv = await encryptBytes(newKey, new TextEncoder().encode(ENC_CHECK_PLAINTEXT));

    await idbPut(STORE_SETTINGS, {
      key: "vault_meta",
      enabled: true,
      salt: Array.from(salt),
      verify: verifyEnv,
    });
    sessionKey = newKey;

    for (const plain of decryptedRecords) {
      if (!plain._locked) {
        await idbPut(STORE_SCREENINGS, await encodeRecord(plain));
      }
    }
    return getVaultStatus();
  }

  async function unlockVault(passphrase) {
    const meta = await idbGet(STORE_SETTINGS, "vault_meta");
    if (!meta || !meta.enabled) return getVaultStatus();
    const key = await deriveAesKey(String(passphrase || ""), new Uint8Array(meta.salt));
    try {
      const plainBuf = await decryptBytes(key, meta.verify);
      const text = new TextDecoder().decode(plainBuf);
      if (text !== ENC_CHECK_PLAINTEXT) throw new Error("Mismatch");
    } catch (_) {
      throw new Error("Incorrect vault passphrase.");
    }
    sessionKey = key;
    return getVaultStatus();
  }

  async function disableVaultPassphrase() {
    const meta = await idbGet(STORE_SETTINGS, "vault_meta");
    if (meta && meta.enabled && !sessionKey) {
      throw new Error("Unlock the vault first before disabling encryption.");
    }
    const existing = await idbGetAll(STORE_SCREENINGS);
    const plainList = [];
    for (const r of existing) {
      plainList.push(await decodeRecord(r));
    }
    sessionKey = null;
    await idbDelete(STORE_SETTINGS, "vault_meta");
    for (const plain of plainList) {
      await idbPut(STORE_SCREENINGS, await encodeRecord(plain));
    }
    return getVaultStatus();
  }

  async function encodeRecord(rec) {
    const vault = await getVaultStatus();
    const copy = { ...rec };
    if (vault.enabled && sessionKey) {
      copy.encrypted = true;
      copy.encrypted_patient_info = await encryptJson(sessionKey, copy.patient_info || {});
      copy.patient_info = {
        patient_id: copy.patient_info?.patient_id ? "[Encrypted]" : "",
        patient_name: "[Encrypted]",
        screening_date: copy.patient_info?.screening_date || "",
        camera_model: copy.patient_info?.camera_model || "",
      };
      if (copy.left_blob instanceof Blob) {
        const ab = await copy.left_blob.arrayBuffer();
        copy.encrypted_left_blob = {
          ...(await encryptBytes(sessionKey, ab)),
          mime: copy.left_blob.type || "image/png",
          name: copy.left_meta?.name || "left_eye.png",
        };
        copy.left_blob = null;
      }
      if (copy.right_blob instanceof Blob) {
        const ab = await copy.right_blob.arrayBuffer();
        copy.encrypted_right_blob = {
          ...(await encryptBytes(sessionKey, ab)),
          mime: copy.right_blob.type || "image/png",
          name: copy.right_meta?.name || "right_eye.png",
        };
        copy.right_blob = null;
      }
    } else {
      copy.encrypted = false;
      delete copy.encrypted_patient_info;
      delete copy.encrypted_left_blob;
      delete copy.encrypted_right_blob;
    }
    return copy;
  }

  async function decodeRecord(raw) {
    if (!raw) return null;
    const out = { ...raw, _locked: false };
    if (raw.encrypted) {
      if (!sessionKey) {
        out._locked = true;
        return out;
      }
      try {
        if (raw.encrypted_patient_info) {
          out.patient_info = await decryptJson(sessionKey, raw.encrypted_patient_info);
        }
        if (raw.encrypted_left_blob && !out.left_blob) {
          const dec = await decryptBytes(sessionKey, raw.encrypted_left_blob);
          out.left_blob = new Blob([dec], { type: raw.encrypted_left_blob.mime || "image/png" });
        }
        if (raw.encrypted_right_blob && !out.right_blob) {
          const dec = await decryptBytes(sessionKey, raw.encrypted_right_blob);
          out.right_blob = new Blob([dec], { type: raw.encrypted_right_blob.mime || "image/png" });
        }
      } catch (_) {
        out._locked = true;
      }
    }
    return out;
  }

  async function saveOfflineScreening({
    local_screening_id = null,
    patient_info = {},
    consent_given = false,
    left_file = null,
    right_file = null,
    keep_existing_left = false,
    keep_existing_right = false,
    sync_status = "PENDING_SYNC",
  }) {
    const existing = local_screening_id ? await getScreening(local_screening_id) : null;
    if (existing && existing._locked) {
      throw new Error("Vault is locked. Unlock before editing this offline record.");
    }
    const nowIso = new Date().toISOString();
    const localId = existing?.local_screening_id || local_screening_id || `LOC-${generateUuid()}`;

    const resolveEye = (newFile, keepOld, oldBlob, oldMeta, oldSynced, eyeKey) => {
      if (newFile instanceof Blob) {
        return {
          blob: newFile,
          meta: { name: newFile.name || `${eyeKey}.png`, size: newFile.size, type: newFile.type || "image/png" },
          synced: false,
          key: `EYE-${eyeKey}-${generateUuid()}`,
        };
      }
      if (keepOld && (oldBlob instanceof Blob || oldMeta)) {
        return {
          blob: oldBlob || null,
          meta: oldMeta || null,
          synced: Boolean(oldSynced),
          key: existing?.[`${eyeKey.toLowerCase()}_idempotency_key`] || `EYE-${eyeKey}-${generateUuid()}`,
        };
      }
      return { blob: null, meta: null, synced: false, key: "" };
    };

    const leftResolved = resolveEye(
      left_file,
      keep_existing_left,
      existing?.left_blob,
      existing?.left_meta,
      existing?.left_synced,
      "OS"
    );
    const rightResolved = resolveEye(
      right_file,
      keep_existing_right,
      existing?.right_blob,
      existing?.right_meta,
      existing?.right_synced,
      "OD"
    );

    const record = {
      local_screening_id: localId,
      idempotency_key: `SYNC-${generateUuid()}`,
      server_screening_id: existing?.server_screening_id || null,
      server_version: existing?.server_version ?? null,
      sync_status,
      ai_status: existing?.ai_status || "PENDING_AI_ANALYSIS",
      consent_given: Boolean(consent_given),
      patient_info: {
        patient_id: String(patient_info.patient_id || "").trim(),
        patient_name: String(patient_info.patient_name || "").trim(),
        age: String(patient_info.age || "").trim(),
        gender: String(patient_info.gender || "").trim(),
        screening_date: String(patient_info.screening_date || nowIso.slice(0, 10)).trim(),
        camera_model: String(patient_info.camera_model || "").trim(),
        notes: String(patient_info.notes || "").trim(),
      },
      left_blob: leftResolved.blob,
      left_meta: leftResolved.meta,
      left_synced: leftResolved.synced,
      left_idempotency_key: leftResolved.key,
      right_blob: rightResolved.blob,
      right_meta: rightResolved.meta,
      right_synced: rightResolved.synced,
      right_idempotency_key: rightResolved.key,
      retry_count: 0,
      next_retry_at: null,
      last_error: "",
      conflict_server_record: null,
      server_result: existing?.server_result || null,
      created_at_utc: existing?.created_at_utc || nowIso,
      updated_at_utc: nowIso,
      synced_at_utc: existing?.synced_at_utc || null,
    };

    const encoded = await encodeRecord(record);
    await idbPut(STORE_SCREENINGS, encoded);
    return record;
  }

  async function getScreening(localId) {
    const raw = await idbGet(STORE_SCREENINGS, localId);
    return decodeRecord(raw);
  }

  async function listOfflineScreenings() {
    const all = await idbGetAll(STORE_SCREENINGS);
    const decoded = await Promise.all(all.map(decodeRecord));
    decoded.sort((a, b) => String(b.updated_at_utc || "").localeCompare(String(a.updated_at_utc || "")));
    return decoded;
  }

  async function patchOfflineScreening(localId, updater) {
    const rec = await getScreening(localId);
    if (!rec) return null;
    if (rec._locked) throw new Error("Encrypted vault is locked.");
    const updated = typeof updater === "function" ? updater(rec) : { ...rec, ...updater };
    updated.updated_at_utc = new Date().toISOString();
    const encoded = await encodeRecord(updated);
    await idbPut(STORE_SCREENINGS, encoded);
    return updated;
  }

  async function deleteOfflineScreening(localId) {
    return idbDelete(STORE_SCREENINGS, localId);
  }

  async function getRetentionDays() {
    const item = await idbGet(STORE_SETTINGS, "retention_days");
    const val = item ? Number(item.value) : DEFAULT_RETENTION_DAYS;
    return Number.isFinite(val) && val >= 1 ? Math.floor(val) : DEFAULT_RETENTION_DAYS;
  }

  async function setRetentionDays(days) {
    const clean = Math.max(1, Math.min(365, Math.floor(Number(days) || DEFAULT_RETENTION_DAYS)));
    await idbPut(STORE_SETTINGS, { key: "retention_days", value: clean });
    return clean;
  }

  async function setLastSyncAt(isoStr) {
    await idbPut(STORE_SETTINGS, { key: "last_sync_at", value: isoStr });
  }

  async function getLastSyncAt() {
    const item = await idbGet(STORE_SETTINGS, "last_sync_at");
    return item ? item.value : null;
  }

  async function pruneSyncedRecords(maxAgeDays = null) {
    const days = maxAgeDays === 0 ? 0 : (maxAgeDays || (await getRetentionDays()));
    const cutoff = Date.now() - days * 86400 * 1000;
    const all = await idbGetAll(STORE_SCREENINGS);
    let removed = 0;
    for (const r of all) {
      // STRICT RULE: Never delete pending, failed, conflicted, or draft offline screenings
      if (r.sync_status === "FULLY_SYNCED") {
        const ts = Date.parse(r.synced_at_utc || r.updated_at_utc || 0);
        if (days === 0 || (Number.isFinite(ts) && ts < cutoff)) {
          await idbDelete(STORE_SCREENINGS, r.local_screening_id);
          removed += 1;
        }
      }
    }
    return removed;
  }

  async function getQueueMetrics() {
    const [records, lastSyncAt] = await Promise.all([listOfflineScreenings(), getLastSyncAt()]);
    let pendingTotal = 0;
    let awaitingUpload = 0;
    let imagesAwaiting = 0;
    let awaitingAi = 0;
    let syncedCount = 0;
    let failedCount = 0;

    for (const r of records) {
      const st = r.sync_status;
      if (st === "FULLY_SYNCED" || st === "AI_ANALYSIS_COMPLETED") {
        syncedCount += 1;
      } else {
        pendingTotal += 1;
      }
      if (["DRAFT", "SAVED_OFFLINE", "PENDING_SYNC", "SYNCING", "SYNC_FAILED", "PARTIALLY_COMPLETED", "CONFLICT"].includes(st)) {
        awaitingUpload += 1;
        if (r.left_meta && !r.left_synced) imagesAwaiting += 1;
        if (r.right_meta && !r.right_synced) imagesAwaiting += 1;
      }
      if (st === "PENDING_AI_ANALYSIS") awaitingAi += 1;
      if (st === "SYNC_FAILED" || st === "CONFLICT") failedCount += 1;
    }

    return {
      totalLocal: records.length,
      pendingTotal,
      awaitingUpload,
      imagesAwaiting,
      awaitingAi,
      syncedCount,
      failedCount,
      lastSyncAt,
    };
  }

  window.NRIndexedDB = {
    generateUuid,
    getVaultStatus,
    enableVaultPassphrase,
    unlockVault,
    disableVaultPassphrase,
    saveOfflineScreening,
    getScreening,
    listOfflineScreenings,
    patchOfflineScreening,
    deleteOfflineScreening,
    getRetentionDays,
    setRetentionDays,
    pruneSyncedRecords,
    getQueueMetrics,
    setLastSyncAt,
    getLastSyncAt,
  };
})();
