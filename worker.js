/* worker.js — ทำงานหนัก (ย่อภาพ, รันโมเดล, ตรวจคุณภาพ) แยกจากหน้าเว็บ หน้าเว็บจะได้ไม่ค้างระหว่างวิเคราะห์ */
importScripts('ort/ort.wasm.min.js', 'core.js', 'engine.js');

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      let last = 0;
      const info = await self.DREngine.init(self.location.href, (got, total) => {
        const t = Date.now();
        if (t - last > 80) { last = t; self.postMessage({ type: 'progress', got, total }); }
      });
      self.postMessage({ type: 'ready', info });
    } else if (m.type === 'analyze') {
      const r = await self.DREngine.analyze(new Uint8ClampedArray(m.buf), m.w, m.h);
      const transfer = [r.input.buffer];
      if (r.cam) transfer.push(r.cam.data.buffer);
      self.postMessage({ type: 'result', id: m.id, r }, transfer);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String((err && err.message) || err) });
  }
};
