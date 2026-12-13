"""prepare_split.py — แบ่งภาพ APTOS เป็น train / val / test (70/15/15) แบบรักษาสัดส่วนแต่ละระยะ

รันจากโฟลเดอร์โปรเจกต์ (เช่น C:\\dr-project):
    python training\\prepare_split.py
อ่าน  aptos\\train.csv และ aptos\\train_images\\
เขียน data3\\train, data3\\val, data3\\test (ใช้ hardlink ถ้าได้ จึงแทบไม่กินพื้นที่เพิ่ม) และ data3\\split.csv
"""
import argparse
import csv
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

CLASSES = ["0_no_dr", "1_mild_npdr", "2_moderate_npdr", "3_severe_npdr", "4_pdr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aptos", default="aptos", help="โฟลเดอร์ที่มี train.csv และ train_images")
    ap.add_argument("--out", default="data3")
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    csv_path = Path(a.aptos) / "train.csv"
    img_dir = Path(a.aptos) / "train_images"
    out = Path(a.out)
    if not csv_path.exists():
        raise SystemExit(f"ไม่พบ {csv_path.resolve()} — รันคำสั่งนี้จากโฟลเดอร์โปรเจกต์")
    if out.exists():
        raise SystemExit(f"{out.resolve()} มีอยู่แล้ว ลบหรือเปลี่ยนชื่อก่อนรันใหม่")

    by_grade = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_grade[int(row["diagnosis"])].append(row["id_code"])

    def place(src, dst):
        try:
            os.link(src, dst)          # hardlink ไม่กินพื้นที่เพิ่ม
        except OSError:
            shutil.copy2(src, dst)     # ถ้าไม่ได้ก็ copy

    rng = random.Random(a.seed)
    table, records = {}, []
    for g in sorted(by_grade):
        ids = sorted(by_grade[g])
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = round(n * a.train), round(n * a.val)
        splits = {"train": ids[:n_tr], "val": ids[n_tr:n_tr + n_va], "test": ids[n_tr + n_va:]}
        for s, lst in splits.items():
            d = out / s / CLASSES[g]
            d.mkdir(parents=True, exist_ok=True)
            for i in lst:
                place(img_dir / f"{i}.png", d / f"{i}.png")
                records.append((i, g, s))
        table[g] = {s: len(v) for s, v in splits.items()}

    with open(out / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_code", "grade", "split"])
        w.writerows(records)

    print("grade  train  val  test")
    for g, c in table.items():
        print(f"{g:>5}  {c['train']:>5}  {c['val']:>3}  {c['test']:>4}")
    print("total ", sum(c["train"] for c in table.values()),
          sum(c["val"] for c in table.values()),
          sum(c["test"] for c in table.values()))


if __name__ == "__main__":
    main()
