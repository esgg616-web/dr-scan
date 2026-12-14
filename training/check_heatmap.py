"""check_heatmap.py — ตรวจว่า heatmap ของโมเดลชี้ตรงรอยโรคแค่ไหน

ใช้ภาพที่ผู้เชี่ยวชาญวาดขอบรอยโรคไว้ทีละพิกเซล: ชุด Segmentation ของ IDRiD (81 ภาพ, สัญญาอนุญาต CC BY 4.0)
ดาวน์โหลดที่ใดที่หนึ่ง แล้วแตกไฟล์ไว้ในโฟลเดอร์เดียว เช่น C:\\dr-project\\idrid
  - Refined IDRiD บน Zenodo: https://zenodo.org/records/17615903
  - IDRiD ต้นฉบับบน IEEE DataPort: https://doi.org/10.21227/H25W98 (ใช้ส่วน A. Segmentation)

รันจากโฟลเดอร์โปรเจกต์:
    python training\\check_heatmap.py idrid --model dr-scan-main\\model.onnx
ต้องใช้ model.onnx ที่มี heatmap (ไฟล์บน GitHub) และ pip install numpy pillow onnxruntime

วิธีวัด (ทำกับ heatmap ขนาด 10x10 ช่องที่โมเดลให้จริง ไม่ใช่ภาพที่เกลี่ยแล้ว)
  - ใช้ heatmap ของระยะ 1-4 ที่โมเดลให้โอกาสสูงสุด = "หลักฐานว่าเป็นเบาหวานขึ้นตาอยู่ตรงไหน"
  - นับเฉพาะช่องที่อยู่ในวงจอประสาทตา ช่องที่มีพิกเซลรอยโรคอย่างน้อย 1 พิกเซลถือเป็น "ช่องรอยโรค"
  - จุดร้อนสุดโดนรอยโรค: ช่องที่ heatmap สูงสุดเป็นช่องรอยโรคหรือไม่ เทียบกับการสุ่มเลือกช่อง
  - AUC: heatmap ให้คะแนนช่องรอยโรคสูงกว่าช่องอื่นแค่ไหน 0.5 = ไม่ต่างจากสุ่ม, 1.0 = แยกได้หมด
  - สัดส่วนสีในช่องรอยโรค เทียบกับสัดส่วนพื้นที่ของช่องรอยโรค

ผลลัพธ์: สรุปบนจอ (ส่งข้อความนี้ให้ Claude ได้เลย) และโฟลเดอร์ heatmap_check
(summary.json, per_image.csv, examples/ ภาพตัวอย่างที่ดีที่สุดและแย่ที่สุด)
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None  # ภาพ IDRiD ขนาด 4288x2848

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ต้องตรงกับ dr_common.py และ core.js
STD = np.array([0.229, 0.224, 0.225], np.float32)
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
ID_RE = re.compile(r"(idrid_\d+)", re.I)
MASK_WORDS = ("groundtruth", "ground truth", "ground_truth", "mask", "label", "annotation")
LESION_NAMES = {
    "ma": "MA", "microaneurysm": "MA", "microaneurysms": "MA",
    "he": "HE", "h": "HE", "haemorrhage": "HE", "haemorrhages": "HE", "hemorrhage": "HE", "hemorrhages": "HE",
    "ex": "EX", "hardexudate": "EX", "hardexudates": "EX",
    "se": "SE", "softexudate": "SE", "softexudates": "SE", "cottonwoolspot": "SE", "cottonwoolspots": "SE",
}
ANATOMY_KEYS = {"od", "bv", "fov", "roi", "oc"}
ANATOMY_WORDS = ("optic", "disc", "disk", "fovea", "macula", "vessel", "cup", "retina", "field")


def type_of(path, rest):
    """ชนิดของ mask จากชื่อไฟล์ (เช่น IDRiD_01_MA) หรือชื่อโฟลเดอร์ (เช่น 1. Microaneurysms)"""
    raw = rest or re.sub(r"^[\w]{1,2}\.\s*", "", path.parent.name)
    key = re.sub(r"[^a-z]", "", raw.lower())
    if key in LESION_NAMES:
        return LESION_NAMES[key], True
    if key in ANATOMY_KEYS or any(w in key for w in ANATOMY_WORDS):
        return raw, False
    return raw, True  # ชนิดที่ไม่รู้จัก นับเป็นรอยโรค แต่แสดงชื่อให้ตรวจ


def find_pairs(root):
    originals, masks = {}, defaultdict(list)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        m = ID_RE.search(p.stem)
        if not m:
            continue
        iid = m.group(1).lower()
        rest = p.stem[m.end():].strip("_- .")
        in_mask_dir = any(w in str(p.parent).lower() for w in MASK_WORDS)
        if rest or in_mask_dir:
            masks[iid].append((p, rest))
        else:
            old = originals.get(iid)
            if old is None or (p.suffix.lower() in (".jpg", ".jpeg") and old.suffix.lower() not in (".jpg", ".jpeg")):
                originals[iid] = p
    return originals, masks


def load_mask(path, size_wh):
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].max(axis=2)
    a = a.astype(np.float32)
    m = a > (a.max() / 2) if a.max() > 0 else np.zeros(a.shape, bool)
    if (m.shape[1], m.shape[0]) != size_wh:
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size_wh, Image.NEAREST)) > 127
    return m


def cell_means(a, ry, rx):
    out = np.zeros((len(ry) - 1, len(rx) - 1), np.float64)
    for i in range(len(ry) - 1):
        for j in range(len(rx) - 1):
            out[i, j] = a[ry[i]:ry[i + 1], rx[j]:rx[j + 1]].mean()
    return out


def rankdata(a):
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / counts)[inv]


def auc(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bootstrap_ci(values, n=2000, seed=0):
    v = np.asarray(values, float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def colorize(t, alpha_scale=0.7):
    """สีแบบเดียวกับหน้าเว็บ: น้ำเงิน -> ฟ้า -> เหลือง -> แดง"""
    stops = np.array([[0.0, 40, 90, 255], [0.35, 0, 220, 255], [0.65, 255, 230, 0], [1.0, 255, 40, 0]])
    rgb = np.stack([np.interp(t, stops[:, 0], stops[:, k]) for k in (1, 2, 3)], -1)
    alpha = np.clip((t - 0.05) / 0.35, 0, 1) * alpha_scale
    return rgb, alpha


def example_image(small_rgb, union_small, heat_t, cell, grid):
    S = small_rgb.shape[0]
    left = small_rgb.astype(np.float32).copy()
    edge = np.asarray(Image.fromarray(union_small.astype(np.uint8) * 255).filter(ImageFilter.FIND_EDGES)) > 0
    left[edge] = (60, 255, 120)
    gray = small_rgb.mean(2, keepdims=True).repeat(3, 2) * 0.85
    up = np.asarray(Image.fromarray(heat_t.astype(np.float32), "F").resize((S, S), Image.BILINEAR))
    rgb, a = colorize(np.clip(up, 0, 1))
    right = gray * (1 - a[..., None]) + rgb * a[..., None]
    right[edge] = (60, 255, 120)
    gh, gw = grid
    i, j = cell
    y0, y1, x0, x1 = int(i * S / gh), int((i + 1) * S / gh) - 1, int(j * S / gw), int((j + 1) * S / gw) - 1
    for img in (left, right):
        img[y0:y1 + 1, [x0, x1]] = 255
        img[[y0, y1], x0:x1 + 1] = 255
    out = np.concatenate([left, np.full((S, 8, 3), 20.0), right], 1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def default_model():
    here = Path(__file__).resolve().parent
    for p in [Path("web_v2/model.onnx"), Path("dr-scan-main/model.onnx"), Path("model.onnx"), here.parent / "model.onnx"]:
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="โฟลเดอร์ที่แตกไฟล์ IDRiD ไว้")
    ap.add_argument("--model", help="model.onnx ที่มี heatmap (ไฟล์บน GitHub)")
    ap.add_argument("--out", default="heatmap_check")
    ap.add_argument("--only", help="นับเฉพาะรอยโรคชนิดนี้ เช่น MA,HE")
    ap.add_argument("--examples", type=int, default=6, help="จำนวนภาพตัวอย่างที่บันทึก")
    ap.add_argument("--field", type=int, default=20, help="ความสว่างขั้นต่ำของพิกเซลที่ถือว่าอยู่ในวงจอประสาทตา")
    a = ap.parse_args()

    import onnxruntime as ort
    model = Path(a.model) if a.model else default_model()
    if model is None or not model.exists():
        raise SystemExit("ไม่พบ model.onnx ให้ระบุ --model path\\to\\model.onnx (ใช้ไฟล์จาก GitHub ที่มี heatmap)")
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    S = inp.shape[2] if isinstance(inp.shape[2], int) else 320
    names = [o.name for o in sess.get_outputs()]
    if "cam" not in names:
        raise SystemExit(f"{model} ไม่มีผลลัพธ์ cam ใช้ model.onnx จาก GitHub หรือแปลงด้วย add_cam_output.py ก่อน")
    only = {t.strip().upper() for t in a.only.split(",")} if a.only else None

    originals, masks = find_pairs(Path(a.dataset))
    found = Counter()
    for lst in masks.values():
        for p, rest in lst:
            t, is_lesion = type_of(p, rest)
            found[(t, is_lesion and (only is None or t.upper() in only))] += 1
    used_types = sorted({t for (t, u) in found if u})
    skipped_types = sorted({t for (t, u) in found if not u})
    print(f"โมเดล: {model} (ภาพเข้า {S}x{S})")
    print(f"พบภาพต้นฉบับ {len(originals)} ภาพ, mask {sum(found.values())} ไฟล์")
    print(f"นับเป็นรอยโรค: {', '.join(used_types) or '-'} | ไม่นับ: {', '.join(skipped_types) or '-'}")
    ids = sorted(i for i in originals if any(type_of(p, r)[1] and (only is None or type_of(p, r)[0].upper() in only)
                                             for p, r in masks.get(i, [])))
    if not ids:
        sample = [str(p) for p in list(Path(a.dataset).rglob("*"))[:15]]
        raise SystemExit("ไม่พบคู่ภาพกับ mask รอยโรค ส่งรายชื่อไฟล์ด้านล่างให้ Claude ดู:\n" + "\n".join(sample))
    print(f"ภาพที่มีทั้งต้นฉบับและ mask รอยโรค: {len(ids)} ภาพ\n")

    out = Path(a.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    rows, keep = [], []
    type_hits = defaultdict(lambda: [0, 0, 0.0])  # hits, n, baseline sum
    for k, iid in enumerate(ids, 1):
        img = Image.open(originals[iid]).convert("RGB")
        W, H = img.size
        small = img.resize((S, S), Image.BILINEAR)
        x = ((np.asarray(small, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        res = dict(zip(names, sess.run(None, {inp.name: x})))
        logits = res[next(n for n in names if n != "cam")][0]
        cam = res["cam"][0]
        gh, gw = cam.shape[1:]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        pred = int(probs.argmax())
        target = 1 + int(probs[1:].argmax())
        d = cam - cam.mean(0, keepdims=True)
        dmap = d[target]

        ry = np.linspace(0, H, gh + 1).round().astype(int)
        rx = np.linspace(0, W, gw + 1).round().astype(int)
        field = cell_means(np.asarray(img).max(2) > a.field, ry, rx) >= 0.5
        union = np.zeros((H, W), bool)
        per_type = {}
        for p, rest in masks[iid]:
            t, is_lesion = type_of(p, rest)
            if not is_lesion or (only and t.upper() not in only):
                continue
            m = load_mask(p, (W, H))
            union |= m
            per_type[t] = per_type.get(t, np.zeros((gh, gw), bool)) | (cell_means(m, ry, rx) > 0)
        lesion = (cell_means(union, ry, rx) > 0) & field
        n_field, n_les = int(field.sum()), int(lesion.sum())
        row = {"id": iid, "pred_grade": pred, "target_grade": target, "p_target": round(float(probs[target]), 4),
               "field_cells": n_field, "lesion_cells": n_les, "types": "+".join(sorted(per_type))}
        if n_les == 0 or n_les == n_field:
            row.update(auc="", hit="", baseline_hit="", heat_in_lesion="", lesion_area="")
            rows.append(row)
            continue
        scores = np.where(field, dmap, -np.inf)
        cell = np.unravel_index(np.argmax(scores), scores.shape)
        hit = bool(lesion[cell])
        base = n_les / n_field
        au = auc(dmap[field], lesion[field])
        pos = np.clip(dmap, 0, None) * field
        heat_in = float(pos[lesion].sum() / pos.sum()) if pos.sum() > 0 else float("nan")
        for t, cells in per_type.items():
            cells = cells & field
            if cells.any():
                type_hits[t][0] += int(cells[cell])
                type_hits[t][1] += 1
                type_hits[t][2] += cells.sum() / n_field
        row.update(auc=round(au, 4), hit=int(hit), baseline_hit=round(base, 4),
                   heat_in_lesion=round(heat_in, 4), lesion_area=round(base, 4))
        rows.append(row)
        dpos = np.clip(d, 0, None)
        heat_t = np.clip(dmap / dpos.max(), 0, 1) if dpos.max() > 0 else np.zeros_like(dmap)
        union_small = np.asarray(Image.fromarray(union.astype(np.uint8) * 255).resize((S, S), Image.BOX)) > 0
        keep.append((au, iid, np.asarray(small), union_small, heat_t, cell, (gh, gw)))
        if k % 10 == 0:
            print(f"  {k}/{len(ids)}")

    ev = [r for r in rows if r["auc"] != ""]
    n = len(ev)
    aucs = [r["auc"] for r in ev]
    hits = [r["hit"] for r in ev]
    bases = [r["baseline_hit"] for r in ev]
    heat_in = [r["heat_in_lesion"] for r in ev if r["heat_in_lesion"] == r["heat_in_lesion"]]
    areas = [r["lesion_area"] for r in ev]
    summary = {
        "model": str(model), "input_size": S, "grid": f"{gh}x{gw}", "images": n,
        "skipped_images": len(rows) - n, "lesion_types": used_types, "excluded_types": skipped_types,
        "pred_grade_counts": dict(Counter(r["pred_grade"] for r in rows)),
        "pointing_hits": int(sum(hits)), "pointing_rate": sum(hits) / n if n else None,
        "pointing_rate_ci95": bootstrap_ci(hits), "pointing_random_baseline": float(np.mean(bases)) if n else None,
        "auc_mean": float(np.mean(aucs)) if n else None, "auc_ci95": bootstrap_ci(aucs),
        "auc_median": float(np.median(aucs)) if n else None,
        "images_auc_above_0_5": int(sum(x > 0.5 for x in aucs)),
        "heat_in_lesion_mean": float(np.mean(heat_in)) if heat_in else None,
        "lesion_area_mean": float(np.mean(areas)) if n else None,
        "per_type": {t: {"hits": h, "images": m, "rate": h / m, "random_baseline": b / m}
                     for t, (h, m, b) in sorted(type_hits.items())},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keep.sort(key=lambda r: r[0])
    chosen = keep[-(a.examples // 2):][::-1] + keep[:a.examples - a.examples // 2]
    for au, iid, small, union_small, heat_t, cell, grid in chosen:
        example_image(small, union_small, heat_t, cell, grid).save(out / "examples" / f"{iid}_auc{au:.2f}.png")

    pct = lambda v: f"{v * 100:.0f}%"
    ci = lambda c: f" (95% CI {pct(c[0])}-{pct(c[1])})" if c else ""
    print(f"\nผลกับภาพ {n} ภาพ (ข้าม {len(rows) - n} ภาพที่ทุกช่องหรือไม่มีช่องไหนมีรอยโรค)")
    print(f"ระยะที่โมเดลทาย: {dict(sorted(summary['pred_grade_counts'].items()))}")
    print(f"ใช้ heatmap ของระยะ 1-4 ที่โอกาสสูงสุด, ตาราง {gh}x{gw} ช่อง")
    print(f"1) จุดร้อนสุดโดนช่องรอยโรค {sum(hits)}/{n} ภาพ = {pct(summary['pointing_rate'])}{ci(summary['pointing_rate_ci95'])}"
          f" | ถ้าสุ่มช่องจะโดนเฉลี่ย {pct(summary['pointing_random_baseline'])}")
    au_ci = summary["auc_ci95"]
    print(f"2) AUC เฉลี่ย {summary['auc_mean']:.3f}" + (f" (95% CI {au_ci[0]:.3f}-{au_ci[1]:.3f})" if au_ci else "")
          + f", มัธยฐาน {summary['auc_median']:.3f}, ภาพที่ AUC > 0.5: {summary['images_auc_above_0_5']}/{n} | สุ่ม = 0.500")
    if heat_in:
        print(f"3) สีตกในช่องรอยโรคเฉลี่ย {pct(summary['heat_in_lesion_mean'])} ขณะที่ช่องรอยโรคกินพื้นที่เฉลี่ย {pct(summary['lesion_area_mean'])}")
    print("แยกตามชนิดรอยโรค (จุดร้อนสุดโดนช่องที่มีรอยโรคชนิดนี้ | ถ้าสุ่ม):")
    for t, v in summary["per_type"].items():
        print(f"   {t:<6} {v['hits']}/{v['images']} = {pct(v['rate'])} | {pct(v['random_baseline'])}")
    print("\nอ่านผล: AUC ใกล้ 0.5 = heatmap ไม่ได้ชี้รอยโรคดีกว่าการสุ่ม, ยิ่งใกล้ 1 ยิ่งชี้ตรง")
    print("รอยโรคเล็กกว่าช่องมาก ช่องรอยโรคจึงแปลว่า 'มีรอยโรคอยู่ในช่องนี้' ไม่ได้แปลว่าชี้ได้ถึงตำแหน่งรอยโรคทีละจุด")
    print(f"บันทึกผลไว้ที่ {out.resolve()}")


if __name__ == "__main__":
    main()
