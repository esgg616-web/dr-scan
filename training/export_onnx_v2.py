"""export_onnx_v2.py — แปลงโมเดลจาก stats_output_v2 เป็น model.onnx สำหรับเว็บ (พร้อมผลลัพธ์ heatmap "cam")

เขียนไฟล์ใหม่ลงโฟลเดอร์ web_v2 (ไม่ทับของเดิม) แล้วเทียบผลกับ PyTorch ให้ดูว่าตรงกัน
วิธีรัน (จากโฟลเดอร์โปรเจกต์):
    python training\\export_onnx_v2.py
ต้องมี: pip install onnx onnxscript onnxruntime
ได้ web_v2\\model.onnx, web_v2\\model_config.json (และคัดลอก risk_config.json ถ้ามี)
ถ้ารัน eval_test.py แล้ว จะได้ web_v2\\model_stats.json (ตัวเลขผลชุด test สำหรับหน้า "เกี่ยวกับโมเดล") ด้วย
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from dr_common import build_model
from add_cam_output import add_cam, verify as verify_cam
try:
    from web_stats import web_stats
except ImportError:   # ยังไม่ได้ดาวน์โหลด web_stats.py มาไว้ในโฟลเดอร์ training
    web_stats = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="stats_output_v2")
    ap.add_argument("--dst", default="web_v2")
    ap.add_argument("--data", default="data3", help="โฟลเดอร์จาก prepare_split.py (ใช้นับจำนวนภาพแต่ละชุด)")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "model_config.json").read_text(encoding="utf-8"))
    size = cfg["img_size"]

    model = build_model(cfg.get("num_classes", 5), pretrained=False)
    model.load_state_dict(torch.load(src / "model_weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    tmp = dst / "model_tmp.onnx"
    out = dst / "model.onnx"

    try:  # ตัวแปลงแบบเดิมก่อน ถ้าใช้ไม่ได้ค่อยใช้แบบ dynamo
        torch.onnx.export(model, (dummy,), str(tmp), input_names=["input"], output_names=["logits"],
                          opset_version=17, dynamo=False)
        print("แปลงด้วย dynamo=False สำเร็จ")
    except Exception as e:
        print(f"dynamo=False ใช้ไม่ได้ ({type(e).__name__}) ลองแบบ dynamo=True")
        torch.onnx.export(model, (dummy,), str(tmp), input_names=["input"], output_names=["logits"],
                          opset_version=17, dynamo=True)

    # รวมทุกอย่างเป็นไฟล์เดียว (เว็บโหลดไฟล์ external data แยกไม่ได้)
    m = onnx.load(str(tmp), load_external_data=True)
    onnx.save_model(m, str(out), save_as_external_data=False)
    for f in dst.iterdir():
        if f != out and f.name.startswith("model_tmp"):
            f.unlink()
    onnx.checker.check_model(str(out))

    # เพิ่มผลลัพธ์ cam สำหรับ heatmap บนเว็บ (ผลทายไม่เปลี่ยน)
    m = add_cam(onnx.load(str(out)))
    onnx.checker.check_model(m)
    onnx.save_model(m, str(out), save_as_external_data=False)
    verify_cam(str(out))

    # เทียบผล PyTorch กับ ONNX
    x = np.random.RandomState(0).randn(4, 3, size, size).astype(np.float32)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    diffs = []
    for i in range(4):
        with torch.no_grad():
            t = model(torch.from_numpy(x[i:i + 1])).numpy()
        o = sess.run(None, {sess.get_inputs()[0].name: x[i:i + 1]})[0]
        diffs.append(float(np.abs(t - o).max()))
    print(f"ค่าต่างสูงสุดระหว่าง PyTorch กับ ONNX: {max(diffs):.2e} (ควรต่ำกว่า 1e-3)")

    params = sum(p.numel() for p in model.parameters())
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    web_cfg = {"img_size": size, "arch": "EfficientNet-B0", "params": int(params),
               "trained_on": "APTOS 2019 (train/val/test 70/15/15)",
               "model_sha256": sha}  # เว็บใช้ตรวจว่าโหลด model.onnx ไฟล์เดียวกับที่ export (กันเครื่องที่เก็บไฟล์เก่าไว้)
    if (src / "risk_config.json").exists():
        shutil.copy2(src / "risk_config.json", dst / "risk_config.json")
        print("คัดลอก risk_config.json แล้ว")
    stats = web_stats(src, Path(a.data), sha) if web_stats else None
    if web_stats is None:
        print("ไม่พบ training\\web_stats.py จึงยังไม่เขียน model_stats.json (ดาวน์โหลดไฟล์นี้จาก GitHub แล้วรันใหม่)")
    stats_path = dst / "model_stats.json"
    if stats:
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
        web_cfg["stats_file"] = stats_path.name   # หน้าเว็บโหลดไฟล์ตัวเลขเฉพาะเมื่อ config บอกว่ามี
        print(f"เขียน model_stats.json จากผล{stats['evalSet']} แล้ว")
    elif stats_path.exists():
        stats_path.unlink()   # ไฟล์จาก export ครั้งก่อนเป็นของโมเดลอื่น
        print("ลบ model_stats.json เก่าในโฟลเดอร์ปลายทางแล้ว (เป็นของโมเดลก่อนหน้า)")
    (dst / "model_config.json").write_text(json.dumps(web_cfg, ensure_ascii=False), encoding="utf-8")
    print(f"ขนาด model.onnx: {out.stat().st_size / 1e6:.1f} MB")
    print(f"SHA-256 ของ model.onnx: {sha[:12]}… (บันทึกใน model_config.json แล้ว ต้องอัปโหลด 2 ไฟล์นี้คู่กัน)")
    print(f"ได้ไฟล์ในโฟลเดอร์ {dst.resolve()}")


if __name__ == "__main__":
    main()
