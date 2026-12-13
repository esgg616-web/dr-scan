"""eval_test.py — วัดผลโมเดลบนชุด test ครั้งสุดท้าย (รันครั้งเดียว หลังเลือกโมเดลเสร็จแล้ว)

ห้ามใช้ผลจากไฟล์นี้กลับไปปรับการตั้งค่าแล้วเทรนใหม่ ไม่อย่างนั้นชุด test จะไม่ใช่ชุดทดสอบจริงอีกต่อไป

วิธีรัน (จากโฟลเดอร์โปรเจกต์):
    python training\\eval_test.py
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, classification_report, roc_auc_score)
from torch.utils.data import DataLoader

from dr_common import CLASSES, FolderDataset, build_model, eval_transform, pick_device, save_json, screening_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data3")
    ap.add_argument("--out", default="stats_output_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    cfg = json.loads((out / "model_config.json").read_text(encoding="utf-8"))
    size = cfg["img_size"]
    device = pick_device()

    model = build_model(cfg.get("num_classes", 5), pretrained=False)
    model.load_state_dict(torch.load(out / "model_weights.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()

    ds = FolderDataset(Path(a.data) / a.split, eval_transform(size))
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=a.workers)
    probs, ys, idxs = [], [], []
    with torch.no_grad():
        for x, y, i in dl:
            probs.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
            ys.append(y)
            idxs.append(i)
    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    idx = torch.cat(idxs).numpy()
    pred = p.argmax(1)

    with open(out / f"{a.split}_probs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "true", "p0", "p1", "p2", "p3", "p4"])
        for row, t, i in zip(p, y, idx):
            wr.writerow([ds.items[i][0].name, int(t), *[f"{v:.6f}" for v in row]])

    cm = confusion_matrix(y, pred, labels=list(range(len(CLASSES))))
    rep = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    try:
        auc = float(roc_auc_score(y, p, multi_class="ovr"))
    except ValueError:
        auc = None
    summary = {
        "split": a.split,
        "n": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 4),
        "qwk": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
        "roc_auc_ovr": round(auc, 4) if auc is not None else None,
        "macro_f1": round(rep["macro avg"]["f1-score"], 4),
        "recall_per_class": [round(rep[c]["recall"], 4) for c in CLASSES],
        "support_per_class": [int(rep[c]["support"]) for c in CLASSES],
        "screening": screening_metrics(y, pred),
        "confusion_matrix": cm.tolist(),
    }
    risk_path = out / "risk_config.json"
    if risk_path.exists():   # ผลของการสรุปความเสี่ยงด้วยเกณฑ์ที่เลือกจากชุด val
        risk = json.loads(risk_path.read_text(encoding="utf-8"))
        t = risk["refer_threshold"]
        p_refer = p[:, 2:].sum(1)
        pred_ref, y_ref = p_refer >= t, y >= 2
        summary["risk_threshold"] = t
        summary["risk_refer_sensitivity"] = {"hit": int((pred_ref & y_ref).sum()), "n": int(y_ref.sum())}
        summary["risk_refer_specificity"] = {"hit": int((~pred_ref & ~y_ref).sum()), "n": int((~y_ref).sum())}
    save_json(out / f"summary_{a.split}.json", summary)
    np.savetxt(out / f"confusion_matrix_{a.split}.csv", cm, fmt="%d", delimiter=",")

    s = summary["screening"]
    print(f"===== ผลบนชุด {a.split} ({len(y)} ภาพ) =====")
    print(f"accuracy {summary['accuracy']:.3f}   QWK {summary['qwk']:.3f}   AUC {summary['roc_auc_ovr']}   macro-F1 {summary['macro_f1']:.3f}")
    print("recall ต่อระยะ:", [f"{r:.2f}" for r in summary["recall_per_class"]], " จำนวนภาพ:", summary["support_per_class"])
    print(f"ตรวจพบ DR (ระยะ 1-4): {s['any_dr_sensitivity']['hit']}/{s['any_dr_sensitivity']['n']}"
          f"   ทายปกติถูก: {s['any_dr_specificity']['hit']}/{s['any_dr_specificity']['n']}")
    print(f"ตรวจพบระยะควรส่งต่อ (2-4): {s['referable_sensitivity']['hit']}/{s['referable_sensitivity']['n']}"
          f"   ทายไม่ต้องส่งต่อถูก: {s['referable_specificity']['hit']}/{s['referable_specificity']['n']}")
    if "risk_threshold" in summary:
        rs, rp = summary["risk_refer_sensitivity"], summary["risk_refer_specificity"]
        print(f"สรุปความเสี่ยง (เกณฑ์ {summary['risk_threshold']}): ตรวจพบกลุ่มควรส่งต่อ {rs['hit']}/{rs['n']}"
              f"   ไม่ส่งต่อเกินจำเป็น {rp['hit']}/{rp['n']}")
    print("confusion matrix (แถว=จริง คอลัมน์=ทาย):")
    print(cm)


if __name__ == "__main__":
    main()
