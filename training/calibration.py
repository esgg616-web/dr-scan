"""calibration.py — ความน่าจะเป็นที่โมเดลบอก เชื่อได้แค่ไหน (calibration)

รันจากโฟลเดอร์โปรเจกต์หลัง eval_test.py (หรือหลังเทรน ถ้ายังไม่มีผลชุด test):
    python training\\calibration.py
อ่าน stats_output_v2\\val_probs.csv และ test_probs.csv (ถ้ามี) แล้ว
  - วัด Expected Calibration Error (ECE, 10 ช่อง) ของ (1) ความมั่นใจของระยะที่ทาย และ
    (2) โอกาสรวมระยะ 2–4 ที่หน้าเว็บใช้ตัดสินส่งต่อ พร้อม Brier score
  - หา temperature T จากชุด val (temperature scaling, Guo et al., 2017) แล้วดูว่า ECE ของชุด test ลดลงไหม
  - วาด reliability diagram ลง stats_output_v2\\figures\\calibration_<ชุด>.png
  - บันทึกตัวเลขใน stats_output_v2\\calibration.json
ไม่เปลี่ยนโมเดลหรือหน้าเว็บ ใช้เป็นข้อมูลในรายงาน
หมายเหตุ: ไฟล์ *_probs.csv เก็บความน่าจะเป็นทศนิยม 6 ตำแหน่ง จึงใช้ log ของความน่าจะเป็นแทน logits
(softmax ไม่เปลี่ยนเมื่อบวกค่าคงที่ทั้งแถว ผลจึงเหมือนใช้ logits จริง ยกเว้นค่าที่ปัดเป็น 0)
ต้องมี: pip install numpy matplotlib
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
MIN_BIN = 5   # ช่องที่มีภาพน้อยกว่านี้ไม่วาดในกราฟ (ยังนับใน ECE)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def read_probs(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["true"]) for r in rows])
    p = np.array([[float(r[f"p{k}"]) for k in range(5)] for r in rows])
    return y, p / p.sum(1, keepdims=True)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def scale(p, t):
    return softmax(np.log(np.clip(p, 1e-12, 1)) / t)


def fit_temperature(y, p):
    """T ที่ทำให้ negative log-likelihood บนชุดนี้ต่ำสุด (ค้นหาแบบตาราง 0.5–3.0)"""
    grid = np.linspace(0.5, 3.0, 251)
    nll = [-np.log(np.clip(scale(p, t)[np.arange(len(y)), y], 1e-12, 1)).mean() for t in grid]
    i = int(np.argmin(nll))
    return float(grid[i]), float(nll[i]), float(nll[int(np.argmin(np.abs(grid - 1.0)))])


def bins_of(score, hit, n_bins=10):
    """ค่าเฉลี่ยความน่าจะเป็น สัดส่วนที่เกิดจริง และจำนวนภาพ ในแต่ละช่อง (0–0.1], ..., (0.9–1.0]"""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(score, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        out.append((float(score[m].mean()) if m.any() else None, float(hit[m].mean()) if m.any() else None, int(m.sum())))
    return out


def ece(score, hit, n_bins=10):
    n = len(score)
    return float(sum(c / n * abs(a - s) for s, a, c in bins_of(score, hit, n_bins) if c))


def measure(y, p):
    conf, top = p.max(1), p.argmax(1)
    p_ref, is_ref = p[:, 2:].sum(1), (y >= 2).astype(float)
    return {"n": int(len(y)), "accuracy": round(float((top == y).mean()), 4),
            "ece_top": round(ece(conf, (top == y).astype(float)), 4),
            "ece_refer": round(ece(p_ref, is_ref), 4),
            "brier_refer": round(float(((p_ref - is_ref) ** 2).mean()), 4)}


def plot(y, p, p_t, t, split, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                         "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    panels = (("Confidence of the predicted grade", lambda q: (q.max(1), (q.argmax(1) == y).astype(float)),
               "fraction correct"),
              ("Probability of grade 2-4 (refer)", lambda q: (q[:, 2:].sum(1), (y >= 2).astype(float)),
               "fraction truly grade 2-4"))
    for col, (title, get, ylab) in enumerate(panels):
        ax, hist = axes[0, col], axes[1, col]
        ax.plot([0, 1], [0, 1], linestyle="--", color=INK2, linewidth=1, label="perfect calibration")
        for q, color, name in ((p, BLUE, "model"), (p_t, ORANGE, f"after temperature T={t:.2f}")):
            score, hit = get(q)
            pts = [(s, a, c) for s, a, c in bins_of(score, hit) if c >= MIN_BIN]   # ช่องที่ภาพน้อยเกินไปไม่วาด
            ax.plot([s for s, _, _ in pts], [a for _, a, _ in pts], marker="o", markersize=5, linewidth=2,
                    color=color, label=f"{name} (ECE {ece(score, hit):.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend(loc="upper left", fontsize=8.5)
        score, _ = get(p)
        counts = [c for _, _, c in bins_of(score, np.zeros_like(score))]
        hist.bar(np.arange(10) / 10 + 0.05, counts, width=0.09, color=BLUE)
        hist.set_ylabel("images")
        hist.set_xlabel("predicted probability")
        hist.grid(axis="x", visible=False)
    fig.suptitle(f"Reliability diagram ({split}, n={len(y)})", fontweight="bold", color=INK)
    fig.text(0.01, 0.005, f"Bins with fewer than {MIN_BIN} images are not plotted (they still count in ECE). "
             "Histogram: images per bin for the model before temperature scaling.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(out / f"calibration_{split}.png", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stats_output_v2", help="โฟลเดอร์ผลการเทรน")
    a = ap.parse_args()
    src = Path(a.out)
    if not (src / "val_probs.csv").exists():
        raise SystemExit(f"ไม่พบ {src / 'val_probs.csv'} (รันหลัง train_v2.py)")
    yv, pv = read_probs(src / "val_probs.csv")
    t, nll_t, nll_1 = fit_temperature(yv, pv)
    result = {"temperature": round(t, 3), "val_nll": {"before": round(nll_1, 4), "after": round(nll_t, 4)}}
    figs = src / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    print(f"temperature ที่ดีที่สุดจากชุด val: T = {t:.2f} (T > 1 = โมเดลมั่นใจเกินจริง, T < 1 = ไม่ค่อยมั่นใจเกินจริง)")
    for split in ("val", "test"):
        f = src / f"{split}_probs.csv"
        if not f.exists():
            continue
        y, p = (yv, pv) if split == "val" else read_probs(f)
        p_t = scale(p, t)
        result[split] = {"before": measure(y, p), "after_temperature": measure(y, p_t)}
        b, c = result[split]["before"], result[split]["after_temperature"]
        print(f"ชุด {split} ({b['n']} ภาพ): ECE ความมั่นใจ {b['ece_top']:.3f} -> {c['ece_top']:.3f}"
              f" · ECE โอกาสระยะ 2-4 {b['ece_refer']:.3f} -> {c['ece_refer']:.3f}"
              f" · Brier {b['brier_refer']:.3f} -> {c['brier_refer']:.3f}")
        plot(y, p, p_t, t, split, figs)
    (src / "calibration.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("บันทึก", (src / "calibration.json").resolve(), "และภาพใน", figs.resolve())
    if "test" in result:
        print("ค่า after_temperature ของชุด test ใช้ T ที่หาจากชุด val เท่านั้น จึงเป็นผลทดสอบที่ไม่ได้ปรับจากชุด test")


if __name__ == "__main__":
    main()
