"""ตรวจค่าเกณฑ์ด่าน "เป็นภาพจอประสาทตาหรือไม่" ให้ตรงกับ checkFundus ใน web/core.js

วิธีใช้ (รันจากโฟลเดอร์โปรเจกต์):
    python training\\calibrate_fundus.py data\\val                 # ภาพ fundus (APTOS)
    python training\\calibrate_fundus.py data\\val meow notfundus  # + ภาพ fundus ชุดอื่น + ภาพที่ไม่ใช่ fundus

โฟลเดอร์ชื่อ notfundus (หรือมีคำว่า not) จะถือว่าเป็นภาพที่ไม่ใช่ fundus
ผลที่ต้องการ:
  - ภาพ fundus ถูกตีทิ้งน้อยที่สุด (ควรต่ำกว่า 1%)
  - ภาพที่ไม่ใช่ fundus หลุดผ่านด่านน้อยที่สุด
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# ===== ต้องตรงกับ CFG ใน core.js =====
CORNER_DARK = 0.20
R_OVER_G = 0.95
R_OVER_B = 0.95
MAX_WHITE = 0.25

S, C = 128, 12
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def features(path):
    img = Image.open(path).convert("RGB").resize((S, S), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float64)
    g = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    corners = np.concatenate([
        g[:C, :C].ravel(), g[:C, -C:].ravel(), g[-C:, :C].ravel(), g[-C:, -C:].ravel()
    ])
    corner_dark = float((corners < 40).mean())
    m = g > 20
    if m.sum() == 0:
        return round(corner_dark, 2), 0.0, 0.0, 0.0
    r, gg, b = (a[..., k][m].sum() for k in range(3))
    white = ((a[..., 0] > 200) & (a[..., 1] > 200) & (a[..., 2] > 200) & m).sum() / m.sum()
    return (round(corner_dark, 2), round(float(r / max(gg, 1)), 2),
            round(float(r / max(b, 1)), 2), round(float(white), 2))


def passes(f):
    return (f[0] >= CORNER_DARK and f[1] >= R_OVER_G and f[2] >= R_OVER_B
            and f[3] <= MAX_WHITE)


def scan(folder):
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)
    rows = []
    for i, p in enumerate(files, 1):
        rows.append((p, features(p)))
        if i % 100 == 0:
            print(f"  ...{i}/{len(files)}")
    return rows


def report(name, rows, expect_fundus):
    if not rows:
        print(f"\n[{name}] ไม่พบรูป")
        return
    f = np.array([r[1] for r in rows])
    fail = [r for r in rows if passes(r[1]) != expect_fundus]
    kind = "fundus" if expect_fundus else "ไม่ใช่ fundus"
    print(f"\n[{name}] {len(rows)} รูป ({kind})")
    for k, label in enumerate(["corner_dark", "R/G", "R/B"]):
        p = np.percentile(f[:, k], [1, 2, 5, 50])
        print(f"  {label:<12} p1={p[0]:.2f}  p2={p[1]:.2f}  p5={p[2]:.2f}  p50={p[3]:.2f}")
    p = np.percentile(f[:, 3], [50, 95, 98, 99])
    print(f"  {'white':<12} p50={p[0]:.2f}  p95={p[1]:.2f}  p98={p[2]:.2f}  p99={p[3]:.2f}")
    word = "ถูกตีว่าไม่ใช่ fundus" if expect_fundus else "หลุดผ่านด่าน"
    print(f"  {word}: {len(fail)} รูป ({len(fail) / len(rows) * 100:.1f}%)")
    for p_, ff in fail[:15]:
        print(f"    {p_.name}  corner={ff[0]}  R/G={ff[1]}  R/B={ff[2]}  white={ff[3]}")


if __name__ == "__main__":
    folders = sys.argv[1:] or ["data/val"]
    print(f"เกณฑ์: corner_dark>={CORNER_DARK}  R/G>={R_OVER_G}  R/B>={R_OVER_B}  white<={MAX_WHITE}")
    for d in folders:
        report(d, scan(d), expect_fundus="not" not in Path(d).name.lower())
