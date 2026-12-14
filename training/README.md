# สคริปต์เทรนโมเดล DR Scan

สคริปต์ชุดนี้ใช้เทรนโมเดลใหม่ วัดผล และแปลงเป็นไฟล์สำหรับเว็บ ทุกคำสั่ง **รันจากโฟลเดอร์โปรเจกต์** (เช่น `C:\dr-project`) ที่มีโฟลเดอร์ `aptos` อยู่ข้างใน

## เตรียมครั้งแรก

1. บนหน้า GitHub ของโปรเจกต์ กด **Code → Download ZIP** แตกไฟล์ แล้วคัดลอกโฟลเดอร์ `training` ไปไว้ใน `C:\dr-project`
2. ติดตั้งแพ็กเกจที่ต้องใช้ (ถ้ายังไม่มี)
   ```
   pip install scikit-learn matplotlib onnx onnxscript onnxruntime
   ```
   ถ้าเครื่องมีการ์ดจอ NVIDIA ให้ใช้ PyTorch รุ่นที่ใช้ GPU ได้ ตรวจด้วย `python -c "import torch; print(torch.cuda.is_available())"` ถ้าได้ `True` แปลว่าใช้ GPU ได้ ถ้าได้ `False` สคริปต์ยังรันบน CPU ได้ แต่จะช้ากว่ามาก

## ขั้นตอน

| ขั้น | คำสั่ง | ได้อะไร |
| --- | --- | --- |
| 1. แบ่งข้อมูล | `python training\prepare_split.py` | `data3\train`, `data3\val`, `data3\test` (70/15/15) |
| 2. เทรน | `python training\train_v2.py` | `stats_output_v2\` โมเดลที่ QWK บนชุด val ดีที่สุด และ `val_probs.csv` |
| 3. เลือกเกณฑ์ส่งต่อ | `python training\choose_threshold.py` | `stats_output_v2\risk_config.json` และกราฟ `threshold_curve.png` |
| 4. วัดผลครั้งสุดท้าย | `python training\eval_test.py` | ผลบนชุด test (รันครั้งเดียว) |
| 5. แปลงเป็นไฟล์เว็บ | `python training\export_onnx_v2.py` | `web_v2\model.onnx` (มี heatmap), `model_config.json`, `risk_config.json`, `model_stats.json` (ตัวเลขผลชุด test สำหรับหน้าเว็บ) |

ขั้นเสริม (แนะนำก่อนแข่ง): ตรวจว่าเว็บให้ผลตรงกับ Python บนเว็บเปิดแท็บ "หลายภาพ" ลากโฟลเดอร์ `data3\val` มาวาง วิเคราะห์ แล้วกด "ดาวน์โหลด CSV" จากนั้นรัน `python training\compare_web.py stats_output_v2\val_probs.csv <ไฟล์ CSV ที่ดาวน์โหลด>` สคริปต์จะบอกว่ากี่ภาพที่ได้ระยะตรงกันและความน่าจะเป็นต่างกันเท่าไร (เว็บต้องใช้โมเดลเดียวกับไฟล์ของ Python)

ข้อสำคัญ:

- ขั้นที่ 2 ปรับค่าได้ เช่น `python training\train_v2.py --img-size 384` ลองกี่ครั้งก็ได้ โดยดูผลจากชุด val
- **ชุด test ใช้แค่ครั้งเดียวในขั้นที่ 4** หลังเลือกโมเดลและเกณฑ์เสร็จแล้ว ถ้าเอาผล test กลับไปปรับแล้วเทรนใหม่ ตัวเลข test จะไม่ใช่ผลทดสอบจริงอีกต่อไป
- เกณฑ์ในขั้นที่ 3 เลือกจากชุด val เท่านั้น ค่าเริ่มต้นคือให้ตรวจพบกลุ่มที่ควรส่งต่อ (ระยะ 2–4) ได้อย่างน้อย 95% เปลี่ยนได้ด้วย `--target-sens 0.90`

## ขึ้นเว็บ

อัปโหลด 4 ไฟล์จาก `web_v2` (`model.onnx`, `model_config.json`, `risk_config.json`, `model_stats.json`) ขึ้น GitHub ทับของเดิม **พร้อมกันในครั้งเดียว** (`model_config.json` มีรหัส SHA-256 ของ `model.onnx` หน้าเว็บใช้ตรวจว่าโหลดโมเดลถูกไฟล์ และการทดสอบบน GitHub จะขึ้นสีแดงถ้าอัปโหลดไม่ครบคู่) เครื่องที่เคยเปิดเว็บจะเห็นว่ารหัสไม่ตรงแล้วโหลดโมเดลใหม่เอง จะเพิ่มเลข `MODEL_VERSION` ใน `sw.js` (เช่น `v2` เป็น `v3`) ด้วยก็ได้ เพื่อล้างไฟล์เก่าในเครื่อง ตัวเลขในหน้า "เกี่ยวกับโมเดล" และกล่อง "ผลแบบนี้เคยถูกแค่ไหน" จะเปลี่ยนเป็นผลชุด test จาก `model_stats.json` เอง (ใช้เฉพาะเมื่อรหัสโมเดลตรงกัน) ไม่ต้องแก้ `index.html`

## สคริปต์อื่น

- `plot_results.py`: วาดกราฟสำหรับรายงานและสไลด์ (loss/accuracy/QWK ในแต่ละรอบ, confusion matrix, สัดส่วนที่ทายถูกของแต่ละระยะ) รัน `python training\plot_results.py` หลังเทรน และรันอีกครั้งหลัง `eval_test.py` จะได้กราฟของชุด test เพิ่ม ภาพอยู่ใน `stats_output_v2\figures` (ต้องมี `pip install matplotlib`)
- `calibration.py`: ดูว่าความน่าจะเป็นที่โมเดลบอกเชื่อได้แค่ไหน (Expected Calibration Error และ reliability diagram ของความมั่นใจ และของโอกาสรวมระยะ 2–4) และลอง temperature scaling ที่หาจากชุด val รัน `python training\calibration.py` หลัง `eval_test.py` ได้ `stats_output_v2\calibration.json` และภาพใน `figures` (ไม่เปลี่ยนโมเดลหรือหน้าเว็บ)
- `compare_web.py`: เทียบผลจากแท็บ "หลายภาพ" บนเว็บกับผลจาก Python ของภาพชุดเดียวกัน
- `check_heatmap.py`: ตรวจว่า heatmap ชี้ตรงรอยโรคแค่ไหน ด้วยภาพ 81 ภาพที่ผู้เชี่ยวชาญวาดขอบรอยโรคไว้ (ชุด Segmentation ของ IDRiD, CC BY 4.0 ดาวน์โหลดจาก https://zenodo.org/records/17615903 หรือ https://doi.org/10.21227/H25W98) รัน `python training\check_heatmap.py <โฟลเดอร์ที่แตกไฟล์> --model <model.onnx จาก GitHub>` ได้ตัวเลขสรุป และภาพตัวอย่างในโฟลเดอร์ `heatmap_check`
- `calibrate_fundus.py`: ตรวจเกณฑ์ของด่าน "เป็นภาพจอประสาทตาหรือไม่" กับภาพจริง เช่น `python training\calibrate_fundus.py data3\val meow notfundus`
- `add_cam_output.py`: เพิ่มผลลัพธ์ heatmap ให้ไฟล์ ONNX ที่มีอยู่แล้ว (`export_onnx_v2.py` เรียกใช้ให้อัตโนมัติ)
- `dr_common.py`: ส่วนที่สคริปต์อื่นใช้ร่วมกัน (โมเดล การเตรียมภาพที่ตรงกับเว็บ การอ่านข้อมูล)
