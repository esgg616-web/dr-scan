"""ตรวจอัตโนมัติทุกครั้งที่อัปโหลดขึ้น GitHub (ดู .github/workflows/test.yml)

รันเองได้: pip install pillow numpy onnx onnxruntime pytest แล้ว pytest -q tests (ต้องมี Node.js)
- การย่อภาพของเว็บ (core.js) ต้องได้ผลตรงกับ PIL ที่ใช้ตอนเทรนทุกพิกเซล
- model.onnx ต้องรับภาพขนาดตาม model_config.json และมีผลลัพธ์ cam ที่ค่าเฉลี่ยเท่ากับ logits
- ไฟล์ตั้งค่า ภาพตัวอย่าง และสคริปต์ของหน้าเว็บต้องถูกต้อง
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

NODE_RESIZE = r"""
const fs = require('fs');
const C = require(process.argv[2]);
const [w, h, ow, oh] = process.argv.slice(4, 8).map(Number);
const buf = fs.readFileSync(process.argv[3]);
const out = C.resizeRGB(new Uint8Array(buf.buffer, buf.byteOffset, buf.length), w, h, ow, oh, 'bilinear');
process.stdout.write(Buffer.from(out.buffer, out.byteOffset, out.length));
"""


def img_size():
    return json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))["img_size"]


def make_image(seed, w, h):
    """ภาพทดสอบที่มีทั้งไล่ระดับสีและจุดสุ่ม ครอบคลุมค่า 0-255"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 255 / max(w - 1, 1), yy * 255 / max(h - 1, 1), (xx + yy) % 256], 2)
    noise = rng.integers(0, 256, (h, w, 3))
    return np.where(rng.random((h, w, 1)) < 0.3, noise, base).astype(np.uint8)


def js_resize(rgb, ow, oh, tmp_path):
    h, w, _ = rgb.shape
    rgba = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], 2)
    raw = tmp_path / "in.raw"
    raw.write_bytes(rgba.tobytes())
    script = tmp_path / "resize.js"
    script.write_text(NODE_RESIZE, encoding="utf-8")
    out = subprocess.run(["node", str(script), str(ROOT / "core.js"), str(raw), str(w), str(h), str(ow), str(oh)],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(oh, ow, 3)


@pytest.mark.parametrize("w,h", [(640, 480), (1024, 768), (300, 200), (2000, 1500), (97, 131), (1500, 1000)])
def test_resize_matches_pil(w, h, tmp_path):
    size = img_size()
    rgb = make_image(w * 7 + h, w, h)
    want = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR))
    got = js_resize(rgb, size, size, tmp_path)
    diff = np.abs(want.astype(int) - got.astype(int))
    assert diff.max() == 0, f"{int((diff > 0).sum())} ค่าสีต่างจาก PIL (ต่างสูงสุด {int(diff.max())})"


def test_model_file():
    ort = pytest.importorskip("onnxruntime")
    size = img_size()
    sess = ort.InferenceSession(str(ROOT / "model.onnx"), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    assert list(inp.shape)[1:] == [3, size, size], f"model.onnx รับภาพ {inp.shape} แต่ model_config.json บอก {size}"
    names = [o.name for o in sess.get_outputs()]
    assert "cam" in names, "model.onnx ไม่มีผลลัพธ์ cam (heatmap) ให้แปลงด้วย training/export_onnx_v2.py หรือ add_cam_output.py"
    x = np.random.default_rng(0).normal(size=(1, 3, size, size)).astype(np.float32)
    res = dict(zip(names, sess.run(None, {inp.name: x})))
    logits = res[next(n for n in names if n != "cam")]
    assert logits.shape == (1, 5)
    assert res["cam"].shape[:2] == (1, 5)
    assert np.allclose(res["cam"].mean(axis=(2, 3)), logits, atol=1e-4), "ค่าเฉลี่ยของ cam ไม่เท่ากับ logits"


def test_configs():
    cfg = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
    assert isinstance(cfg["img_size"], int) and 64 <= cfg["img_size"] <= 1024
    risk = json.loads((ROOT / "risk_config.json").read_text(encoding="utf-8"))
    assert 0 < risk["refer_threshold"] < 1
    assert 0 < risk["normal_threshold"] < 1
    sw = (ROOT / "sw.js").read_text(encoding="utf-8")
    assert re.search(r"const MODEL_VERSION = '[^']+';", sw)


def test_samples():
    data = json.loads((ROOT / "samples" / "samples.json").read_text(encoding="utf-8"))
    for s in data["samples"]:
        assert re.fullmatch(r"[\w.-]+", s["file"]), f"ชื่อไฟล์ไม่ถูกต้อง: {s['file']}"
        path = ROOT / "samples" / s["file"]
        assert path.exists(), f"ไม่พบ samples/{s['file']}"
        assert path.stat().st_size < 1_000_000, f"samples/{s['file']} ใหญ่เกิน 1 MB"
        assert s.get("credit") and s.get("license"), f"samples/{s['file']} ต้องระบุ credit และ license"
        assert not s.get("source") or s["source"].startswith("https://")


def test_scripts_parse(tmp_path):
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    blocks = re.findall(r"<script>([\s\S]*?)</script>", html)
    assert blocks, "ไม่พบสคริปต์ใน index.html"
    page = tmp_path / "page.js"
    page.write_text("".join("new Function(" + json.dumps(b) + ");\n" for b in blocks), encoding="utf-8")
    subprocess.run(["node", str(page)], check=True)
    for f in ["core.js", "engine.js", "worker.js", "sw.js"]:
        subprocess.run(["node", "--check", str(ROOT / f)], check=True)


def test_offline_files_exist():
    """ไฟล์ที่ sw.js เก็บไว้ใช้ออฟไลน์ต้องมีอยู่จริง ถ้าขาดไฟล์เดียว การติดตั้งออฟไลน์จะล้มทั้งหมด"""
    sw = (ROOT / "sw.js").read_text(encoding="utf-8")
    listed = re.findall(r"'\./([^']+)'", sw.split("self.addEventListener('install'")[0])
    assert len(listed) > 10
    missing = [f for f in listed if not (ROOT / f).exists()]
    assert not missing, f"sw.js อ้างถึงไฟล์ที่ไม่มี: {missing}"
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in html, "หน้าเว็บไม่ควรโหลดไฟล์จากบริการภายนอก"

