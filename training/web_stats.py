"""web_stats.py — สร้างตัวเลขผลการทดสอบสำหรับหน้า "เกี่ยวกับโมเดล" ของเว็บ (model_stats.json)

export_onnx_v2.py เรียกใช้ให้เอง ไม่ต้องรันแยก ไฟล์นี้ไม่ใช้ torch จึงทดสอบบน GitHub ได้
"""
import csv
import json


def web_stats(src, data, sha):
    """ตัวเลขผลชุด test สำหรับหน้า "เกี่ยวกับโมเดล" ของเว็บ (ผูกกับรหัสของ model.onnx ไฟล์นี้)"""
    p = src / "summary_test.json"
    if not p.exists():
        print("ยังไม่มี summary_test.json (รัน eval_test.py ก่อน) จึงยังไม่เขียน model_stats.json")
        return None
    if p.stat().st_mtime < (src / "model_weights.pt").stat().st_mtime:
        print("summary_test.json เก่ากว่าโมเดล (เทรนใหม่หลังวัดผล) ให้รัน eval_test.py ใหม่ก่อน จึงยังไม่เขียน model_stats.json")
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    counts = {}
    if (data / "split.csv").exists():
        with open(data / "split.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                counts[r["split"]] = counts.get(r["split"], 0) + 1
    line = "APTOS 2019 Blindness Detection (Kaggle)"
    if counts:
        line += (f" {sum(counts.values()):,} รูป แบ่ง train {counts.get('train', 0):,} / val {counts.get('val', 0):,}"
                 f" / test {counts.get('test', 0):,} แบบ stratified")
    out = {"model_sha256": sha, "split": s["split"], "n": s["n"], "evalSet": f"ชุด {s['split']} {s['n']:,} รูป",
           "accuracy": s["accuracy"], "qwk": s["qwk"], "auc": s.get("roc_auc_ovr"), "macroF1": s["macro_f1"],
           "cm": s["confusion_matrix"], "data": line}
    if "risk_threshold" in s:
        out["risk"] = {"threshold": s["risk_threshold"], "sensitivity": s["risk_refer_sensitivity"],
                       "specificity": s["risk_refer_specificity"]}
    return out


def valid_stats(s):
    """ตรวจรูปแบบเดียวกับ validStats() ใน index.html"""
    n01 = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
    hit_n = lambda o: isinstance(o, dict) and isinstance(o.get("hit"), int) and isinstance(o.get("n"), int) and 0 <= o["hit"] <= o["n"]
    cm = s.get("cm")
    return (isinstance(s.get("model_sha256"), str) and isinstance(s.get("split"), str) and isinstance(s.get("evalSet"), str)
            and isinstance(s.get("n"), int) and all(n01(s.get(k)) for k in ("accuracy", "qwk", "macroF1"))
            and (s.get("auc") is None or n01(s["auc"]))
            and isinstance(cm, list) and len(cm) == 5 and all(isinstance(r, list) and len(r) == 5 and
                                                               all(isinstance(v, int) and v >= 0 for v in r) for r in cm)
            and (s.get("risk") is None or (n01(s["risk"].get("threshold")) and hit_n(s["risk"].get("sensitivity"))
                                           and hit_n(s["risk"].get("specificity")))))
