const CACHE_VERSION = "netrarakshak-static-v3";
const STATIC_ASSETS = [
  "/",
  "/offline.html",
  "/manifest.webmanifest",
  "/static/styles.css",
  "/static/app.js",
  "/static/i18n/index.js",
  "/static/i18n/locales/en.json",
  "/static/i18n/locales/kn.json",
  "/static/fonts/NotoSansKannada-Regular.ttf",
  "/static/fonts/NotoSansKannada-Bold.ttf",
  "/static/js/native_bridge.js",
  "/static/js/offline_db.js",
  "/static/js/sync_manager.js",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png",
  "/static/icons/icon.svg",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_VERSION)
      .then((cache) => cache.addAll(STATIC_ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  // Clean up old static caches ONLY — never touch IndexedDB patient/offline stores
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith("netrarakshak-static-") && key !== CACHE_VERSION)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  const url = new URL(req.url);

  // Never cache API calls, uploads, PDF reports, or non-GET requests
  if (req.method !== "GET" || url.origin !== self.location.origin || url.pathname.startsWith("/api/")) {
    return;
  }

  // Navigation requests: network-first, fall back to cached shell "/", then offline.html
  if (req.mode === "navigate") {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_VERSION).then((c) => c.put("/", copy)).catch(() => {});
          }
          return res;
        })
        .catch(async () => {
          const cachedShell = await caches.match("/");
          if (cachedShell) return cachedShell;
          const offlineFallback = await caches.match("/offline.html");
          return offlineFallback || Response.error();
        })
    );
    return;
  }

  // Static app assets: stale-while-revalidate for fast offline startup & clean updates
  event.respondWith(
    caches.match(req).then((cached) => {
      const networkFetch = fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE_VERSION).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => cached);
      return cached || networkFetch;
    })
  );
});

self.addEventListener("sync", (event) => {
  if (event.tag === "netrarakshak-sync-screenings") {
    event.waitUntil(
      self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
        clients.forEach((client) => client.postMessage({ type: "TRIGGER_SCREENING_SYNC" }));
      })
    );
  }
});
