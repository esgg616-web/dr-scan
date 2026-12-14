"""ตรวจอัตโนมัติทุกครั้งที่อัปโหลดขึ้น GitHub (ดู .github/workflows/test.yml)

รันเองได้: pip install pillow numpy onnx onnxruntime pytest แล้ว pytest -q tests (ต้องมี Node.js)
- การย่อภาพของเว็บ (core.js) ต้องได้ผลตรงกับ PIL ที่ใช้ตอนเทรนทุกพิกเซล
- model.onnx ต้องรับภาพขนาดตาม model_config.json และมีผลลัพธ์ cam ที่ค่าเฉลี่ยเท่ากับ logits
- ไฟล์ตั้งค่า ภาพตัวอย่าง และสคริปต์ของหน้าเว็บต้องถูกต้อง
"""
import json
import re
import subprocess
import sys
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


def test_model_matches_config():
    """model.onnx กับ model_config.json ต้องมาจากการ export ครั้งเดียวกัน (อัปโหลดครบคู่)"""
    import hashlib
    cfg = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
    want = cfg.get("model_sha256")
    assert want, "model_config.json ไม่มี model_sha256 ใช้ไฟล์จาก export_onnx_v2.py"
    got = hashlib.sha256((ROOT / "model.onnx").read_bytes()).hexdigest()
    assert got == want, ("model.onnx ไม่ตรงกับ model_config.json: อัปโหลด model.onnx และ model_config.json "
                         "จากโฟลเดอร์ web_v2 ชุดเดียวกันพร้อมกัน")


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


def run_page_functions(tmp_path, body):
    """ดึงฟังก์ชันจาก index.html มารันด้วย node"""
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    qwk = re.search(r"function qwkOf\(cm\)\{[\s\S]*?\n\}", html).group(0)
    split = re.search(r"const SPLIT = [\s\S]*?;\nconst isSplit = [\s\S]*?;\n", html).group(0)
    js = tmp_path / "logic.js"
    js.write_text(qwk + "\n" + split + "\n" + body, encoding="utf-8")
    out = subprocess.run(["node", str(js)], capture_output=True, check=True, text=True).stdout
    return json.loads(out)


def test_qwk_and_split_rules(tmp_path):
    cases = {
        # ความน่าจะเป็นที่โมเดลให้จริงกับภาพจาก รพ.สต. (ไม่มีข้อมูลระบุตัวตน)
        "split": [[0.3075, 0.0001, 0.0001, 0.0028, 0.6895], [0.2505, 0.0009, 0.0239, 0.5890, 0.1358],
                  [0.8170, 0.0004, 0.0184, 0.1332, 0.0310], [0.2692, 0.0002, 0.0541, 0.0011, 0.6753]],
        "not_split": [[0.4582, 0.0014, 0.5383, 0.0018, 0.0002], [0.9300, 0.0045, 0.0380, 0.0018, 0.0258],
                      [0.0046, 0.0026, 0.1232, 0.1936, 0.6760], [0.9956, 0.0036, 0.0006, 0.0, 0.0002]],
    }
    body = f"""
const cases = {json.dumps(cases)};
const entry = (p, ok = true) => ({{ probs: p, a: {{ isFundus: true, assessable: ok }} }});
const cm = [[350,8,3,0,0],[4,46,22,1,1],[0,18,164,12,6],[1,0,13,18,7],[0,7,11,7,34]];
console.log(JSON.stringify({{
  qwk: qwkOf(cm),
  split: cases.split.map(p => isSplit(entry(p))),
  notSplit: cases.not_split.map(p => isSplit(entry(p))),
  unassessable: isSplit(entry(cases.split[0], false)),
}}));
"""
    r = run_page_functions(tmp_path, body)
    assert abs(r["qwk"] - 0.892) < 0.0005, r["qwk"]   # ตรงกับ QWK ของชุด val ที่รายงาน
    assert all(r["split"]), r["split"]
    assert not any(r["notSplit"]), r["notSplit"]
    assert r["unassessable"] is False


def test_plot_results(tmp_path):
    """สคริปต์วาดกราฟต้องอ่านไฟล์ผลการเทรนได้ และบันทึกภาพครบ"""
    pytest.importorskip("matplotlib")
    out = tmp_path / "stats_output_v2"
    out.mkdir()
    rows = ["epoch,train_loss,train_acc,val_loss,val_acc,val_qwk,lr,seconds"]
    for e in range(1, 9):
        rows.append(f"{e},{1.4 - e * 0.1:.4f},{0.5 + e * 0.05:.4f},{1.3 - e * 0.08:.4f},"
                    f"{0.45 + e * 0.04:.4f},{0.4 + e * 0.06:.4f},3.00e-04,60")
    (out / "training_history.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    cm = "350,8,3,0,0\n4,46,22,1,1\n0,18,164,12,6\n1,0,13,18,7\n0,7,11,7,34\n"
    (out / "confusion_matrix_val.csv").write_text(cm, encoding="utf-8")
    (out / "confusion_matrix_test.csv").write_text(cm, encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "plot_results.py"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    figs = out / "figures"
    for name in ("training_curves", "confusion_matrix_val", "recall_val", "confusion_matrix_test", "recall_test"):
        img = Image.open(figs / f"{name}.png")
        assert img.width > 600 and img.height > 300, name


FAKE_SUMMARY = {"split": "test", "n": 549, "accuracy": 0.81, "qwk": 0.88, "roc_auc_ovr": 0.93, "macro_f1": 0.66,
                "confusion_matrix": [[262, 5, 3, 0, 0], [3, 33, 18, 1, 0], [1, 15, 120, 9, 5], [0, 0, 11, 12, 6], [0, 5, 9, 6, 25]],
                "risk_threshold": 0.31, "risk_refer_sensitivity": {"hit": 214, "n": 224},
                "risk_refer_specificity": {"hit": 301, "n": 325}}   # ตัวเลขสมมติสำหรับทดสอบเท่านั้น


def test_web_stats(tmp_path):
    """export สร้าง model_stats.json จากผลชุด test ได้ถูกรูปแบบ และไม่ใช้ผลที่เก่ากว่าโมเดล"""
    import os
    import time
    sys.path.insert(0, str(ROOT / "training"))
    from web_stats import valid_stats, web_stats
    src, data = tmp_path / "stats", tmp_path / "data3"
    src.mkdir()
    data.mkdir()
    (src / "model_weights.pt").write_bytes(b"x")
    rows = ["id_code,grade,split"] + [f"a{i},0,train" for i in range(7)] + ["b1,0,val", "c1,0,test", "c2,1,test"]
    (data / "split.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert web_stats(src, data, "ab" * 32) is None   # ยังไม่ได้รัน eval_test.py
    (src / "summary_test.json").write_text(json.dumps(FAKE_SUMMARY), encoding="utf-8")
    os.utime(src / "model_weights.pt", (time.time() - 100, time.time() - 100))
    out = web_stats(src, data, "ab" * 32)
    assert out and valid_stats(out)
    assert out["evalSet"] == "ชุด test 549 รูป" and "train 7 / val 1 / test 2" in out["data"]
    assert out["risk"]["threshold"] == 0.31 and out["model_sha256"] == "ab" * 32
    os.utime(src / "summary_test.json", (time.time() - 200, time.time() - 200))   # เทรนใหม่หลังวัดผล
    assert web_stats(src, data, "ab" * 32) is None


def test_model_stats_file():
    """model_config.json ที่อ้างถึง model_stats.json ต้องมีไฟล์นั้น ถูกรูปแบบ และเป็นของ model.onnx ที่อยู่บนเว็บ"""
    cfg = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
    p = ROOT / "model_stats.json"
    name = cfg.get("stats_file")
    if not name:
        assert not p.exists(), "มี model_stats.json แต่ model_config.json ไม่ได้อ้างถึง อัปโหลด 2 ไฟล์จาก web_v2 ชุดเดียวกัน"
        pytest.skip("ยังไม่มี model_stats.json หน้าเว็บใช้ตัวเลขที่เขียนไว้ในหน้า")
    assert name == "model_stats.json" and p.exists(), "model_config.json อ้างถึง model_stats.json แต่ยังไม่ได้อัปโหลดไฟล์นั้น"
    sys.path.insert(0, str(ROOT / "training"))
    from web_stats import valid_stats
    s = json.loads(p.read_text(encoding="utf-8"))
    assert valid_stats(s), "model_stats.json รูปแบบไม่ถูกต้อง"
    assert s["model_sha256"] == cfg["model_sha256"], "model_stats.json เป็นของโมเดลอื่น อัปโหลดจาก web_v2 ชุดเดียวกัน"


def test_calibration(tmp_path):
    """calibration.py ต้องหา temperature ได้ใกล้ค่าจริงจากข้อมูลจำลองที่มั่นใจเกินจริง 2 เท่า และ ECE ต้องลดลง"""
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(1)
    out = tmp_path / "stats_output_v2"
    out.mkdir()
    for split, n in (("val", 550), ("test", 549)):
        z = rng.normal(0, 1.3, (n, 5)) + np.array([1.5, 0, 0.6, -0.5, -0.2])
        pc = np.exp(z - z.max(1, keepdims=True))
        pc /= pc.sum(1, keepdims=True)
        y = [int(rng.choice(5, p=r)) for r in pc]
        po = np.exp(2 * z - (2 * z).max(1, keepdims=True))
        po /= po.sum(1, keepdims=True)
        rows = ["file,true,p0,p1,p2,p3,p4"] + [f"i{i}.png,{t}," + ",".join(f"{v:.6f}" for v in r)
                                              for i, (t, r) in enumerate(zip(y, po))]
        (out / f"{split}_probs.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "calibration.py"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    assert 1.6 < res["temperature"] < 2.5
    t = res["test"]
    assert t["after_temperature"]["ece_top"] < t["before"]["ece_top"]
    assert t["after_temperature"]["ece_refer"] < t["before"]["ece_refer"]
    assert t["after_temperature"]["accuracy"] == t["before"]["accuracy"]   # temperature ไม่เปลี่ยนระยะที่ทาย
    for split in ("val", "test"):
        assert Image.open(out / "figures" / f"calibration_{split}.png").width > 600
