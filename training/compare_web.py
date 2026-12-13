"""compare_web.py — ตรวจว่าเว็บให้ผลตรงกับ Python (PyTorch) เมื่อใช้ภาพชุดเดียวกัน

ใช้ยืนยันว่าตัวเลขที่รายงาน (ซึ่งคำนวณด้วย Python) ตรงกับสิ่งที่ผู้ใช้ได้จริงบนเว็บ

ขั้นตอน
1. มีไฟล์ผลจาก Python อยู่แล้ว: stats_output_v2\\val_probs.csv (จาก train_v2.py)
   หรือ stats_output_v2\\test_probs.csv (จาก eval_test.py)
2. บนเว็บ เปิดแท็บ "หลายภาพ" ลากโฟลเดอร์ภาพชุดเดียวกันมาวาง (เช่น data3\\val ทั้งโฟลเดอร์)
   กดวิเคราะห์ แล้วกด "ดาวน์โหลด CSV"
3. รันจากโฟลเดอร์โปรเจกต์:
       python training\\compare_web.py stats_output_v2\\val_probs.csv DR-Scan-batch-20270105-1930.csv

เว็บต้องใช้โมเดลเดียวกับที่สร้างไฟล์ผลของ Python (ถ้ายังไม่ได้อัปโหลดโมเดลใหม่ขึ้นเว็บ ให้เทียบกับผลของโมเดลเดิม)
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def stem(name):
    return Path(str(name).replace("\\", "/")).stem.strip().lower()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("python_csv", help="val_probs.csv หรือ test_probs.csv")
    ap.add_argument("web_csv", help="ไฟล์ CSV ที่ดาวน์โหลดจากแท็บหลายภาพ")
    ap.add_argument("--tol", type=float, default=0.01, help="ค่าต่างสูงสุดของความน่าจะเป็นที่ถือว่าตรงกัน (ค่าเริ่มต้น 0.01)")
    a = ap.parse_args()

    py = {stem(r["file"]): r for r in read_csv(a.python_csv)}
    web = {stem(r["file"]): r for r in read_csv(a.web_csv)}
    common = sorted(set(py) & set(web))
    print(f"ไฟล์ Python {len(py)} ภาพ, ไฟล์เว็บ {len(web)} ภาพ, ชื่อตรงกัน {len(common)} ภาพ")
    if not common:
        raise SystemExit("ไม่มีชื่อไฟล์ที่ตรงกัน ตรวจว่าใช้ภาพชุดเดียวกัน")

    diffs, same, worst, unreadable = [], 0, [], []
    gate = Counter()
    for k in common:
        w = web[k]
        if w.get("p0", "") == "":
            unreadable.append(w["file"])
            continue
        pp = np.array([float(py[k][f"p{i}"]) for i in range(5)])
        pw = np.array([float(w[f"p{i}"]) for i in range(5)])
        d = float(np.abs(pp - pw).max())
        diffs.append(d)
        same += int(pp.argmax() == pw.argmax())
        worst.append((d, w["file"], int(pp.argmax()), int(pw.argmax())))
        if w.get("assessable") == "no":
            gate[w.get("reason", "") or "ไม่ระบุ"] += 1

    n = len(diffs)
    diffs = np.array(diffs)
    ok = int((diffs <= a.tol).sum())
    print(f"\nเทียบได้ {n} ภาพ")
    print(f"ระยะที่โอกาสสูงสุดตรงกัน: {same}/{n} ({same / n * 100:.2f}%)")
    print(f"ความน่าจะเป็นต่างกันไม่เกิน {a.tol}: {ok}/{n} ({ok / n * 100:.2f}%)")
    print(f"ค่าต่างสูงสุด {diffs.max():.4f}, มัธยฐาน {np.median(diffs):.5f}, เปอร์เซ็นไทล์ที่ 99 {np.percentile(diffs, 99):.4f}")
    print("(ไฟล์ CSV จากเว็บเก็บความน่าจะเป็น 4 ตำแหน่ง ค่าต่างที่ต่ำกว่า 0.0001 จึงวัดไม่ได้)")
    if unreadable:
        print(f"เว็บเปิดไม่ได้ {len(unreadable)} ภาพ เช่น {', '.join(unreadable[:5])}")
    if gate:
        print(f"\nด่านตรวจของเว็บให้ 'ประเมินไม่ได้' หรือ 'ไม่ใช่ภาพจอประสาทตา' {sum(gate.values())} ภาพ (Python ไม่มีด่านนี้):")
        for reason, c in gate.most_common(8):
            print(f"  {c:>4}  {reason}")

    worst.sort(reverse=True)
    print("\nต่างกันมากที่สุด 10 ภาพ (ค่าต่าง, ไฟล์, ระยะจาก Python, ระยะจากเว็บ)")
    for d, f, p1, p2 in worst[:10]:
        print(f"  {d:.4f}  {f}  {p1} {p2}")

    only_py, only_web = sorted(set(py) - set(web)), sorted(set(web) - set(py))
    if only_py:
        print(f"\nมีเฉพาะในไฟล์ Python {len(only_py)} ภาพ เช่น {', '.join(only_py[:5])}")
    if only_web:
        print(f"มีเฉพาะในไฟล์เว็บ {len(only_web)} ภาพ เช่น {', '.join(only_web[:5])}")


if __name__ == "__main__":
    main()
