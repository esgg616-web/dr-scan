/* engine.js — โหลดโมเดลและวิเคราะห์ภาพ 1 ภาพ
 * ใช้ได้ทั้งใน Web Worker (worker.js) และในหน้าเว็บโดยตรง (กรณีเบราว์เซอร์ใช้ worker ไม่ได้)
 * ต้องโหลด ort.wasm.min.js และ core.js ก่อนไฟล์นี้
 */
(function (root) {
  'use strict';

  const now = () => (root.performance ? root.performance.now() : Date.now());
  let session = null;
  let imgSize = 320;
  let info = {};

  async function fetchWithProgress(url, onProgress, init) {
    const resp = await fetch(url, init);
    if (!resp.ok) throw new Error('โหลด ' + url.split('/').pop() + ' ไม่ได้ (HTTP ' + resp.status + ')');
    const total = Number(resp.headers.get('Content-Length')) || 0;
    if (!resp.body || !resp.body.getReader) return new Uint8Array(await resp.arrayBuffer());
    const reader = resp.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      if (onProgress) onProgress(got, total);
    }
    const out = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out;
  }

  async function sha256hex(bytes) {
    const subtle = root.crypto && root.crypto.subtle;
    if (!subtle) return '';   // เปิดแบบไม่ปลอดภัย (http ที่ไม่ใช่ localhost) ตรวจไม่ได้
    const d = new Uint8Array(await subtle.digest('SHA-256', bytes));
    return Array.from(d, b => b.toString(16).padStart(2, '0')).join('');
  }

  /** ลบ model.onnx ที่ service worker เก็บไว้ (กรณีเป็นไฟล์เก่า) ให้โหลดใหม่จากเว็บ */
  async function dropCachedModel() {
    if (!root.caches) return;
    for (const key of await root.caches.keys()) {
      if (key.startsWith('drscan-heavy-')) await (await root.caches.open(key)).delete('model.onnx', { ignoreSearch: true });
    }
  }

  async function init(baseUrl, onProgress) {
    const t0 = now();
    root.ort.env.wasm.numThreads = 1;
    root.ort.env.wasm.proxy = false;
    root.ort.env.wasm.wasmPaths = new URL('ort/', baseUrl).href; // ใช้ URL เต็มกันสับสนเรื่อง path
    try {
      const cfg = await (await fetch(new URL('model_config.json', baseUrl).href)).json();
      if (cfg.img_size) imgSize = cfg.img_size;
      info = cfg;
    } catch (e) { /* ใช้ค่าเริ่มต้น 320 */ }
    const modelUrl = new URL('model.onnx', baseUrl).href;
    let buf = await fetchWithProgress(modelUrl, onProgress);
    // ตรวจว่าไฟล์โมเดลตรงกับ model_config.json ถ้าไม่ตรง (เครื่องเก็บไฟล์เก่าไว้) ลบแล้วโหลดใหม่ 1 ครั้ง
    const want = String(info.model_sha256 || '').toLowerCase();
    let sha = '';
    try { sha = await sha256hex(buf); } catch (e) { sha = ''; }
    let integrity = !want || !sha ? 'unchecked' : sha === want ? 'ok' : 'mismatch';
    if (integrity === 'mismatch') {
      try { await dropCachedModel(); } catch (e) { /* ลบไม่ได้ก็โหลดใหม่ต่อไป */ }
      buf = await fetchWithProgress(modelUrl, onProgress, { cache: 'reload' });
      sha = await sha256hex(buf);
      integrity = sha === want ? 'reloaded' : 'mismatch';
    }
    session = await root.ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
    info = Object.assign({}, info, {
      img_size: imgSize,
      model_mb: Math.round(buf.length / 1048576 * 10) / 10,
      has_cam: session.outputNames.includes('cam'),
      sha256: sha,
      integrity,
      load_ms: Math.round(now() - t0),
    });
    return info;
  }

  /** วิเคราะห์ภาพ rgba (w*h*4) คืนผลทุกอย่างที่หน้าเว็บต้องใช้ */
  async function analyze(rgba, w, h) {
    if (!session) throw new Error('ยังโหลดโมเดลไม่เสร็จ');
    const C = root.DRCore;
    const T = {};
    const tAll = now();

    let t = now();
    const f = C.checkFundus(rgba, w, h);
    T.fundus = now() - t;

    t = now();
    const rgb = C.resizeRGB(rgba, w, h, imgSize, imgSize, 'bilinear');
    const x = C.normalizeCHW(rgb, imgSize);
    T.prepare = now() - t;

    t = now();
    const feeds = { [session.inputNames[0]]: new root.ort.Tensor('float32', x, [1, 3, imgSize, imgSize]) };
    const out = await session.run(feeds);
    T.model = now() - t;
    const logitsName = session.outputNames.find(n => n !== 'cam');
    const logits = Array.from(out[logitsName].data);
    const probs = C.softmax(logits);
    let cam = null;
    if (out.cam) {
      const d = out.cam.dims; // [1, 5, h, w]
      cam = { data: Float32Array.from(out.cam.data), classes: d[1], h: d[2], w: d[3] };
    }

    t = now();
    const q = C.measureQuality(rgba, w, h);
    T.quality = now() - t;

    const a = C.assess(q, probs, f);
    T.total = now() - tAll;
    return {
      probs, logits, q, f, a, cam,
      topIdx: probs.indexOf(Math.max(...probs)),
      input: rgb, size: imgSize, srcW: w, srcH: h,
      timings: T,
    };
  }

  root.DREngine = { init, analyze, info: () => info };
})(typeof self !== 'undefined' ? self : this);
