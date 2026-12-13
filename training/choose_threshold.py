"""choose_threshold.py — เลือกเกณฑ์ "ควรพบจักษุแพทย์" จากความน่าจะเป็นของชุด val

แนวคิด: pRefer = p2 + p3 + p4 (โอกาสอยู่ในกลุ่มที่ควรส่งต่อ คือระยะ 2 ขึ้นไป)
ยิ่งตั้งเกณฑ์ต่ำ ยิ่งไม่พลาดคนที่ควรส่งต่อ (sensitivity สูง) แต่จะส่งต่อคนที่ไม่จำเป็นมากขึ้น (specificity ต่ำ)
สคริปต์นี้หาเกณฑ์ที่สูงที่สุดที่ยังได้ sensitivity ไม่ต่ำกว่าเป้า (ค่าเริ่มต้น 95%)

ใช้ชุด val เท่านั้น ห้ามใช้ชุด test เลือกเกณฑ์

วิธีรัน (จากโฟลเดอร์โปรเจกต์):
    python training\\choose_threshold.py
    python training\\choose_threshold.py --target-sens 0.90
ได้ไฟล์ stats_output_v2\\risk_config.json และกราฟ stats_output_v2\\threshold_curve.png
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    y = np.array([int(r["true"]) for r in rows])
    p = np.array([[float(r[f"p{k}"]) for k in range(5)] for r in rows])
    return y, p


def rates(y_ref, score, t):
    pred = score >= t
    tp = int((pred & y_ref).sum()); fn = int((~pred & y_ref).sum())
    tn = int((~pred & ~y_ref).sum()); fp = int((pred & ~y_ref).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return sens, spec, tp, fn, tn, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stats_output_v2")
    ap.add_argument("--target-sens", type=float, default=0.95, help="sensitivity ขั้นต่ำของกลุ่มที่ควรส่งต่อ")
    ap.add_argument("--normal", type=float, default=0.5, help="เกณฑ์ p0 สำหรับ 'ไม่พบสัญญาณชัดเจน'")
    a = ap.parse_args()
    out = Path(a.out)
    y, p = load(out / "val_probs.csv")
    y_ref = y >= 2
    p_refer = p[:, 2:].sum(1)

    ts = np.round(np.arange(0.01, 1.0, 0.01), 2)
    curve = [(t, *rates(y_ref, p_refer, t)) for t in ts]
    ok = [c for c in curve if c[1] >= a.target_sens]
    if not ok:
        raise SystemExit(f"ไม่มีเกณฑ์ไหนได้ sensitivity ≥ {a.target_sens}")
    best = max(ok, key=lambda c: c[0])        # เกณฑ์สูงสุดที่ยังได้ตามเป้า = specificity ดีที่สุดภายใต้เป้า
    youden = max(curve, key=lambda c: c[1] + c[2] - 1)
    at50 = [c for c in curve if c[0] == 0.5][0]

    t = float(best[0])
    print(f"ชุด val: {len(y)} ภาพ (ควรส่งต่อ {int(y_ref.sum())} ภาพ)")
    print(f"เกณฑ์ 0.50 (ค่าเริ่มต้นเดิม): sensitivity {at50[1]:.3f}  specificity {at50[2]:.3f}")
    print(f"เกณฑ์ที่เลือก {t:.2f} (เป้า sensitivity ≥ {a.target_sens:.2f}): sensitivity {best[1]:.3f} ({best[3]}/{best[3] + best[4]})"
          f"  specificity {best[2]:.3f} ({best[5]}/{best[5] + best[6]})")
    print(f"อ้างอิง: เกณฑ์ที่ Youden's J สูงสุด {youden[0]:.2f}: sensitivity {youden[1]:.3f} specificity {youden[2]:.3f}")

    # จำนวนภาพในแต่ละระดับความเสี่ยง แยกตามระยะจริง
    level = np.where(p_refer >= t, "refer", np.where(p[:, 0] >= a.normal, "normal", "watch"))
    print("\nระดับความเสี่ยง × ระยะจริง (ชุด val)")
    print("ระดับ      " + "  ".join(f"ระยะ{g}" for g in range(5)))
    for lv in ["normal", "watch", "refer"]:
        cnt = [int(((level == lv) & (y == g)).sum()) for g in range(5)]
        print(f"{lv:<9} " + "  ".join(f"{c:>5}" for c in cnt))

    cfg = {
        "refer_threshold": round(t, 2),
        "normal_threshold": a.normal,
        "source": f"val {len(y)} ภาพ",
        "target_sensitivity": a.target_sens,
        "val_sensitivity": round(best[1], 4),
        "val_specificity": round(best[2], 4),
        "date": date.today().isoformat(),
    }
    (out / "risk_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nบันทึก {(out / 'risk_config.json').resolve()}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(ts, [c[1] for c in curve], label="sensitivity (refer cases found)")
        ax[0].plot(ts, [c[2] for c in curve], label="specificity (non-refer correctly kept)")
        ax[0].axvline(t, color="k", ls="--", lw=1)
        ax[0].set_xlabel("threshold on p(grade 2-4)"); ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=8)
        ax[0].set_title(f"chosen threshold {t:.2f}")
        fpr = [1 - c[2] for c in curve]; tpr = [c[1] for c in curve]
        ax[1].plot(fpr, tpr); ax[1].plot([0, 1], [0, 1], color="#bbb", lw=1)
        ax[1].scatter([1 - best[2]], [best[1]], color="k", zorder=3)
        ax[1].set_xlabel("1 - specificity"); ax[1].set_ylabel("sensitivity"); ax[1].set_title("ROC: refer vs not refer (val)")
        fig.tight_layout(); fig.savefig(out / "threshold_curve.png", dpi=150)
        print(f"กราฟ {(out / 'threshold_curve.png').resolve()}")
    except ImportError:
        print("(ไม่มี matplotlib จึงไม่ได้วาดกราฟ: pip install matplotlib)")


if __name__ == "__main__":
    main()
