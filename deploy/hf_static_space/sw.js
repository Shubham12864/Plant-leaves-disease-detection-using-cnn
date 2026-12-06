const CACHE_VERSION = 'plantcnn-pwa-v3';
const ORT_CDN_PREFIX = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';
const PRECACHE_ASSETS = [
  './',
  './index.html',
  './manifest.json',
  './calibration_config.json',
  './taxonomy_bundle.json',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './samples/tomato_early_blight.jpg',
  './samples/corn_common_rust.jpg',
  './samples/apple_scab.jpg',
  './samples/potato_late_blight.jpg',
  './samples/apple_healthy.jpg',
];
const ORT_RUNTIME_ASSETS = [
  `${ORT_CDN_PREFIX}ort.min.js`,
  `${ORT_CDN_PREFIX}ort-wasm-simd-threaded.mjs`,
  `${ORT_CDN_PREFIX}ort-wasm-simd-threaded.wasm`,
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_VERSION).then(async (cache) => {
      await cache.addAll(PRECACHE_ASSETS);
      // Best-effort pre-cache of ORT runtime assets so cached models still run fully offline
      await Promise.allSettled(ORT_RUNTIME_ASSETS.map((url) => cache.add(url)));
    })
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((key) => key !== CACHE_VERSION)
          .map((key) => caches.delete(key))
      )
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  const isSameOrigin = url.origin === self.location.origin;
  const isOrtCdn = url.href.startsWith(ORT_CDN_PREFIX);

  // Skip other third-party URLs and large .onnx binaries (persisted in IndexedDB instead)
  if (!isSameOrigin && !isOrtCdn) return;
  if (url.pathname.endsWith('.onnx')) return;

  // Network-first for HTML navigation and runtime JSON configs so updates roll out promptly while working offline
  if (
    isSameOrigin &&
    (request.mode === 'navigate' ||
      url.pathname.endsWith('.html') ||
      url.pathname.endsWith('calibration_config.json') ||
      url.pathname.endsWith('taxonomy_bundle.json'))
  ) {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response.ok) {
            const copy = response.clone();
            caches.open(CACHE_VERSION).then((cache) => cache.put(request, copy));
          }
          return response;
        })
        .catch(() =>
          caches.match(request).then((cached) => {
            if (cached) return cached;
            return request.mode === 'navigate' || url.pathname.endsWith('.html')
              ? caches.match('./index.html')
              : new Response('', { status: 503, statusText: 'Offline' });
          })
        )
    );
    return;
  }

  // Cache-first for static app assets, icons, samples, and pinned ORT v1.21.0 JS/WASM files
  event.respondWith(
    caches.match(request).then(
      (cached) =>
        cached ||
        fetch(request).then((response) => {
          if (response.ok) {
            const copy = response.clone();
            caches.open(CACHE_VERSION).then((cache) => cache.put(request, copy));
          }
          return response;
        })
    )
  );
});
