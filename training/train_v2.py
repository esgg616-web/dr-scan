"""train_v2.py — เทรน EfficientNet-B0 รอบใหม่บน data3 (train/val/test 70/15/15)

ใช้ชุด train เทรน, ใช้ชุด val เลือกโมเดลที่ดีที่สุด (QWK สูงสุด) และหยุดเทรนเมื่อไม่ดีขึ้น
ไม่แตะชุด test เลย (ใช้ eval_test.py ตอนท้ายครั้งเดียว)

วิธีรัน (จากโฟลเดอร์โปรเจกต์ เช่น C:\\dr-project):
    python training\\train_v2.py
    python training\\train_v2.py --img-size 384 --epochs 40      (ปรับค่าได้)
ผลอยู่ที่โฟลเดอร์ stats_output_v2
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, confusion_matrix, classification_report
from torch.utils.data import DataLoader

from dr_common import (CLASSES, FolderDataset, build_model, eval_transform, train_transform,
                       pick_device, save_json, screening_metrics)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data3")
    ap.add_argument("--out", default="stats_output_v2")
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30, help="จำนวนรอบสูงสุด")
    ap.add_argument("--patience", type=int, default=7, help="หยุดถ้า QWK ไม่ดีขึ้นกี่รอบติด")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="ใช้ทดสอบสคริปต์เท่านั้น")
    return ap.parse_args()


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, n, probs_all, y_all, idx_all = 0.0, 0, [], [], []
    for x, y, idx in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        tot_loss += loss.item() * len(y)
        n += len(y)
        probs_all.append(torch.softmax(logits.float(), 1).detach().cpu())
        y_all.append(y.cpu())
        idx_all.append(idx)
    probs = torch.cat(probs_all).numpy()
    y = torch.cat(y_all).numpy()
    return tot_loss / n, probs, y, torch.cat(idx_all).numpy()


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    tr = FolderDataset(Path(a.data) / "train", train_transform(a.img_size))
    va = FolderDataset(Path(a.data) / "val", eval_transform(a.img_size))
    counts = tr.counts()
    print("ภาพชุด train ต่อระยะ:", counts.tolist(), " ชุด val:", va.counts().tolist())

    # ถ่วงน้ำหนักแบบเดียวกับรอบก่อน: N / (จำนวนคลาส × จำนวนภาพในคลาส)
    w = counts.sum() / (len(CLASSES) * counts)
    print("น้ำหนักแต่ละระยะ:", np.round(w, 2).tolist())
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, drop_last=True, **kw)
    vl = DataLoader(va, batch_size=a.batch * 2, shuffle=False, **kw)

    model = build_model(len(CLASSES), pretrained=not a.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    hist_path = out / "training_history.csv"
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_qwk", "lr", "seconds"])

    best_qwk, best_epoch, wait = -math.inf, 0, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_p, tr_y, _ = run_epoch(model, tl, device, criterion, optimizer, scaler)
        va_loss, va_p, va_y, va_idx = run_epoch(model, vl, device, criterion)
        sched.step()
        tr_acc = float((tr_p.argmax(1) == tr_y).mean())
        va_pred = va_p.argmax(1)
        va_acc = float((va_pred == va_y).mean())
        qwk = float(cohen_kappa_score(va_y, va_pred, weights="quadratic"))
        sec = time.time() - t0
        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{tr_loss:.4f}", f"{tr_acc:.4f}", f"{va_loss:.4f}", f"{va_acc:.4f}",
                                    f"{qwk:.4f}", f"{lr:.2e}", f"{sec:.0f}"])
        mark = ""
        if qwk > best_qwk:
            best_qwk, best_epoch, wait = qwk, ep, 0
            torch.save(model.state_dict(), out / "model_weights.pt")
            best = (va_p, va_y, va_idx, va_loss, va_acc)
            mark = "  <- ดีที่สุด บันทึกแล้ว"
        else:
            wait += 1
        print(f"รอบ {ep:2d}/{a.epochs}  train acc {tr_acc:.3f}  val acc {va_acc:.3f}  val QWK {qwk:.3f}  ({sec:.0f} วินาที){mark}")
        if wait >= a.patience:
            print(f"QWK ไม่ดีขึ้น {a.patience} รอบติด หยุดเทรน")
            break

    # ----- สรุปผลบน val ของโมเดลที่ดีที่สุด -----
    va_p, va_y, va_idx, va_loss, va_acc = best
    va_pred = va_p.argmax(1)
    with open(out / "val_probs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "true", "p0", "p1", "p2", "p3", "p4"])
        for p, y, i in zip(va_p, va_y, va_idx):
            wr.writerow([va.items[i][0].name, int(y), *[f"{v:.6f}" for v in p]])
    cm = confusion_matrix(va_y, va_pred, labels=list(range(len(CLASSES))))
    np.savetxt(out / "confusion_matrix_val.csv", cm, fmt="%d", delimiter=",")
    rep = classification_report(va_y, va_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    with open(out / "classification_report_val.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "precision", "recall", "f1", "support"])
        for k in CLASSES + ["macro avg", "weighted avg"]:
            r = rep[k]
            wr.writerow([k, f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1-score']:.4f}", int(r["support"])])
    save_json(out / "model_config.json", {"img_size": a.img_size, "arch": "efficientnet_b0", "num_classes": len(CLASSES)})
    summary = {
        "split": "val (ใช้เลือกโมเดล ยังไม่ใช่ผลสุดท้าย)",
        "best_epoch": best_epoch,
        "val_accuracy": round(va_acc, 4),
        "val_qwk": round(best_qwk, 4),
        "val_recall_per_class": [round(rep[c]["recall"], 4) for c in CLASSES],
        "screening": screening_metrics(va_y, va_pred),
        "confusion_matrix": cm.tolist(),
        "settings": vars(a),
    }
    save_json(out / "summary_val.json", summary)
    print("\n===== สรุป (ชุด val) =====")
    print(f"รอบที่ดีที่สุด: {best_epoch}  accuracy {va_acc:.3f}  QWK {best_qwk:.3f}")
    print("recall ต่อระยะ:", [f"{rep[c]['recall']:.2f}" for c in CLASSES])
    print("confusion matrix (แถว=จริง คอลัมน์=ทาย):")
    print(cm)
    print(f"ไฟล์อยู่ที่ {out.resolve()}")


if __name__ == "__main__":  # จำเป็นบน Windows เมื่อใช้ num_workers > 0
    main()
