/* sw.js — ทำให้ DR Scan ใช้งานออฟไลน์ได้
 *
 * - หน้าเว็บและสคริปต์ (index.html, core.js, model_config.json): ดึงจากเน็ตก่อน ถ้าไม่มีเน็ตใช้ของที่เก็บไว้
 *   จะได้เห็นเวอร์ชันใหม่ทันทีหลังอัปโหลดขึ้น GitHub
 * - โมเดลและ onnxruntime (ไฟล์ใหญ่): ใช้ของที่เก็บไว้ก่อน โหลดจากเน็ตแค่ครั้งแรก
 * - ภาพตัวอย่างใน samples/ (ถ้ามี): เก็บไว้ตอนติดตั้ง จะได้สาธิตแบบออฟไลน์ได้
 *
 * เมื่อเปลี่ยน model.onnx ให้อัปโหลด model_config.json ที่ export มาคู่กันด้วย (มีรหัส SHA-256 ของโมเดล)
 * หน้าเว็บจะเทียบรหัส ถ้าเครื่องเก็บโมเดลเก่าไว้จะลบแล้วโหลดใหม่เอง การเพิ่มเลข MODEL_VERSION ช่วยล้าง cache เก่าเพิ่มอีกชั้น
 */
const MODEL_VERSION = 'v2';
const SHELL_CACHE = 'drscan-shell';
const HEAVY_CACHE = 'drscan-heavy-' + MODEL_VERSION;

const SHELL = ['./', './index.html', './core.js', './engine.js', './worker.js', './model_config.json', './risk_config.json', './manifest.webmanifest',
               './icons/icon-192.png', './icons/icon-512.png', './fonts/fonts.css',
               './fonts/ibm-plex-sans-thai-thai-300-normal.woff2', './fonts/ibm-plex-sans-thai-latin-300-normal.woff2', './fonts/ibm-plex-sans-thai-thai-400-normal.woff2', './fonts/ibm-plex-sans-thai-latin-400-normal.woff2', './fonts/ibm-plex-sans-thai-thai-500-normal.woff2', './fonts/ibm-plex-sans-thai-latin-500-normal.woff2', './fonts/ibm-plex-sans-thai-thai-600-normal.woff2', './fonts/ibm-plex-sans-thai-latin-600-normal.woff2', './fonts/ibm-plex-sans-thai-thai-700-normal.woff2', './fonts/ibm-plex-sans-thai-latin-700-normal.woff2', './fonts/space-grotesk-latin-400-normal.woff2', './fonts/space-grotesk-latin-500-normal.woff2', './fonts/space-grotesk-latin-600-normal.woff2', './fonts/space-grotesk-latin-700-normal.woff2'];
const HEAVY = ['./model.onnx', './ort/ort.wasm.min.js', './ort/ort-wasm-simd-threaded.mjs',
               './ort/ort-wasm-simd-threaded.wasm'];

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const shell = await caches.open(SHELL_CACHE);
    await shell.addAll(SHELL);
    await cacheSamples(shell);
    const heavy = await caches.open(HEAVY_CACHE);
    // โหลดไฟล์ใหญ่ทีละไฟล์ ไฟล์ไหนมีแล้วไม่โหลดซ้ำ
    for (const url of HEAVY) {
      if (!(await heavy.match(url))) await heavy.add(url);
    }
    await self.skipWaiting();
  })());
});

async function cacheSamples(cache) {
  try {
    const res = await fetch('./samples/samples.json', { cache: 'no-cache' });
    if (!res.ok) return;
    const j = await res.clone().json();
    await cache.put('./samples/samples.json', res);
    const list = Array.isArray(j) ? j : (j && j.samples) || [];
    for (const s of list) {
      if (s && typeof s.file === 'string' && /^[\w.-]+$/.test(s.file)) {
        try { await cache.add('./samples/' + s.file); } catch (e) { /* ภาพไหนโหลดไม่ได้ก็ข้ามไป */ }
      }
    }
  } catch (e) { /* ไม่มีภาพตัวอย่างก็ไม่เป็นไร */ }
}

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith('drscan-heavy-') && key !== HEAVY_CACHE) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

function isHeavy(url) {
  return url.pathname.endsWith('/model.onnx') || url.pathname.includes('/ort/');
}

self.addEventListener('fetch', event => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return; // ไฟล์จากที่อื่น ให้เบราว์เซอร์จัดการเอง

  if (isHeavy(url)) {
    event.respondWith((async () => {
      const cache = await caches.open(HEAVY_CACHE);
      const hit = await cache.match(req, { ignoreSearch: true });
      if (hit) return hit;
      const res = await fetch(req);
      if (res.ok) cache.put(req, res.clone());
      return res;
    })());
    return;
  }

  event.respondWith((async () => {
    const cache = await caches.open(SHELL_CACHE);
    try {
      const res = await fetch(req);
      if (res.ok) cache.put(req, res.clone());
      return res;
    } catch (e) {
      const hit = await cache.match(req, { ignoreSearch: true });
      if (hit) return hit;
      if (req.mode === 'navigate') {
        const page = await cache.match('./index.html');
        if (page) return page;
      }
      throw e;
    }
  })());
});
