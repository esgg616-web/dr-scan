"""plot_results.py — วาดกราฟสำหรับรายงานและสไลด์จากผลการเทรน

รันจากโฟลเดอร์โปรเจกต์หลังเทรน (และหลัง eval_test.py ถ้ามีผลชุด test แล้ว):
    python training\\plot_results.py
ได้ภาพ PNG ในโฟลเดอร์ stats_output_v2\\figures
  - training_curves.png      loss และ accuracy/QWK ในแต่ละรอบ พร้อมรอบที่ดีที่สุด
  - confusion_matrix_val.png / confusion_matrix_test.png   จำนวนภาพ และร้อยละของแต่ละแถว
  - recall_val.png / recall_test.png   สัดส่วนที่ทายถูกของแต่ละระยะ
ข้อความในภาพเป็นภาษาอังกฤษ เพราะฟอนต์ตั้งต้นของ matplotlib ไม่มีอักษรไทย
ต้องมี: pip install matplotlib numpy
"""
import argparse
import csv
from pathlib import Path

import numpy as np

GRADES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
# สีจากชุดสีที่ผ่านการตรวจสำหรับผู้ที่แยกสีได้ยาก (ฟ้า ส้ม เขียวน้ำทะเล) และไล่ระดับสีฟ้าสำหรับ heatmap
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(plt):
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def read_history(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def read_cm(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in csv.reader(f):
            nums = []
            for x in line:
                try:
                    nums.append(int(float(x)))
                except ValueError:
                    pass
            if len(nums) >= 5:
                rows.append(nums[-5:])
    return np.array(rows[-5:]) if len(rows) >= 5 else None


def end_labels(ax, x, items, gap):
    """ป้ายค่าที่ปลายเส้น เลื่อนออกจากกันถ้าค่าใกล้กันเกินไป"""
    items = sorted(items, key=lambda t: t[0])
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (y0, text), y in zip(items, ys):
        ax.annotate(text, (x, y0), xytext=(x, y), textcoords="data", va="center", fontsize=8.5, color=INK,
                    annotation_clip=False)


def plot_history(plt, h, out):
    ep = h["epoch"]
    best = int(np.argmax(h["val_qwk"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(ep, h["train_loss"], color=BLUE, label="train loss")
    ax.plot(ep, h["val_loss"], color=ORANGE, label="val loss")
    span = max(h["train_loss"].max(), h["val_loss"].max()) - min(h["train_loss"].min(), h["val_loss"].min())
    end_labels(ax, ep[-1] + 0.4, [(h[k][-1], f"{n} {h[k][-1]:.2f}") for k, n in (("train_loss", "train"), ("val_loss", "val"))], span * 0.07)
    ax.set_title("Loss")
    ax.set_xlabel("epoch")
    ax = axes[1]
    ax.plot(ep, h["train_acc"], color=BLUE, label="train accuracy")
    ax.plot(ep, h["val_acc"], color=ORANGE, label="val accuracy")
    ax.plot(ep, h["val_qwk"], color=AQUA, label="val QWK")
    end_labels(ax, ep[-1] + 0.4, [(h[k][-1], f"{n} {h[k][-1]:.3f}")
                                  for k, n in (("train_acc", "train acc"), ("val_acc", "val acc"), ("val_qwk", "val QWK"))], 0.055)
    ax.set_ylim(0, 1.02)
    ax.set_title("Accuracy and QWK")
    ax.set_xlabel("epoch")
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.axvline(ep[best], color=INK2, linestyle="--", linewidth=1)
        ax.legend(loc="best", fontsize=8.5)
        ax.margins(x=0.02)
        right = ep[-1] + max(1.0, (ep[-1] - ep[0]) * 0.22)
        ax.set_xlim(ep[0] - 0.5, right)
    axes[1].annotate(f"best epoch {int(ep[best])}\nval QWK {h['val_qwk'][best]:.3f}", (ep[best], 0.04),
                     xytext=(5, 0), textcoords="offset points", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", facecolor="white")
    plt.close(fig)


def plot_cm(plt, cm, split, out):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    rowpct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(rowpct, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            dark = rowpct[i, j] > 0.55
            ax.text(j, i, f"{cm[i, j]}\n{rowpct[i, j] * 100:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5), GRADES)
    ax.set_yticks(range(5), [f"{g} (n={n})" for g, n in zip(GRADES, cm.sum(1))])
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    ax.set_xticks(np.arange(-0.5, 5), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"Confusion matrix ({split}, n={cm.sum()}, accuracy {acc * 100:.1f}%)")
    fig.text(0.01, 0.01, "Cell: number of images, and % of the true-grade row. Colour follows the row %.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / f"confusion_matrix_{split}.png", facecolor="white")
    plt.close(fig)


def plot_recall(plt, cm, split, out):
    n = cm.sum(1)
    recall = np.diag(cm) / np.maximum(n, 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(5)[::-1]
    ax.barh(y, recall, color=BLUE, height=0.6)
    for yi, r in zip(y, recall):
        ax.text(r + 0.015, yi, f"{r * 100:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [f"{g} (n={c})" for g, c in zip(GRADES, n)])
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Recall by grade ({split})")
    fig.tight_layout()
    fig.savefig(out / f"recall_{split}.png", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stats_output_v2", help="โฟลเดอร์ผลการเทรน")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    src = Path(a.out)
    fig_dir = src / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    if (src / "training_history.csv").exists():
        plot_history(plt, read_history(src / "training_history.csv"), fig_dir)
        made.append("training_curves.png")
    for split in ("val", "test"):
        p = src / f"confusion_matrix_{split}.csv"
        cm = read_cm(p) if p.exists() else None
        if cm is not None:
            plot_cm(plt, cm, split, fig_dir)
            plot_recall(plt, cm, split, fig_dir)
            made += [f"confusion_matrix_{split}.png", f"recall_{split}.png"]
    if not made:
        raise SystemExit(f"ไม่พบ training_history.csv หรือ confusion_matrix_*.csv ใน {src.resolve()}")
    print("บันทึกกราฟไว้ที่", fig_dir.resolve())
    for m in made:
        print("  ", m)


if __name__ == "__main__":
    main()
